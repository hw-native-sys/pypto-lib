# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Decode indexer query preparation, key publication, scoring, and TopK."""

from __future__ import annotations

from pathlib import Path

from gemm import gemm_bf16_to_bf16
import pypto.language as pl
from config import CACHE_ROWS_DYN
from config import (
    B_DYN, FLASH, INDEX_BLOCKS_DYN, INDEX_CACHE_GROUP, INDEX_POOL_BLOCKS_DYN,
    INDEX_POOL_POSITIONS_DYN, TABLE_DYN, T_DYN,
)


# model config
D = FLASH.hidden_size
HEAD_DIM = FLASH.head_dim
INDEX_H = FLASH.index_n_heads
INDEX_DIM = FLASH.index_head_dim
INDEX_TOPK = FLASH.index_topk
Q_LORA = FLASH.q_lora_rank
ROPE_DIM = FLASH.qk_rope_head_dim
CANDIDATE_BLOCK_SIZE = FLASH.candidate_block_size
CANDIDATE_TOPK_BLOCKS = FLASH.candidate_topk_blocks

INDEX_KEY_EPS = FLASH.rms_norm_eps
_SCALE_COUNT = INDEX_DIM // INDEX_CACHE_GROUP

# tiling
INDEX_PROJ_N_TILE = 128
INDEX_WEIGHT_K_SPLIT_TILE = 4
INDEX_WEIGHT_K_TILE = 256
INDEX_PROJ_K_TILE = 256
INDEX_KEY_BYTE_TILE = 256
INDEX_KEY_ROW_TILE = 8
INDEX_KEY_SLOT_TILE = 32
SCORE_TILE = 256
SCORE_RUN_TILE = 6
SCORE_ROWS_TILE = SCORE_RUN_TILE * INDEX_H
SCORE_BATCH_TILE = 16
SCORE_SHARD_CACHE = 25600
SCORE_MERGE_CACHE = 16384


from lightning_indexer import (
    ATTENTION, POOL, LI_SOURCE, LI_INCLUDES, METADATA, _score_prepare,
    idx_q_pypto, prepare_score_metadata, score_paged,
)


@pl.jit.inline(auto_scope=False)
def publish_index_rows(
    source: pl.Tensor[[T_DYN, INDEX_DIM], pl.BF16],
    weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    cosine: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sine: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    scales: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, _SCALE_COUNT], pl.FP8E8M0],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Publish normalized and rotated MXFP4 index keys with one writer per page."""
    slot_capacity = pl.tensor.dim(slots, 0)
    slots_matrix = pl.reshape(slots, [1, slot_capacity])
    row_groups = (num_tokens + 95) // 96
    workers = pl.max(1, pl.min(pl.min(num_tokens, row_groups * 4), pl.system.available_cluster_count()))
    cache_rows = pl.tensor.dim(cache, 0) * pl.tensor.dim(cache, 1)
    cache_flat = pl.reshape(cache, [cache_rows, INDEX_DIM // 2])
    scale_flat = pl.reshape(scales, [cache_rows, _SCALE_COUNT])
    with pl.spmd(workers, name_hint="idx_k_norm_rope_publish"):
        worker = pl.tile.get_block_idx()
        gamma_tile = pl.load(weight, [0], [INDEX_DIM], target_memory=pl.MemorySpace.Vec)
        source_batch = pl.tile.create(
            [INDEX_KEY_ROW_TILE, INDEX_DIM], pl.BF16,
            target_memory=pl.MemorySpace.Vec,
        )
        cosine_batch = pl.tile.create(
            [INDEX_KEY_ROW_TILE, ROPE_DIM // 2], pl.FP32,
            target_memory=pl.MemorySpace.Vec,
        )
        sine_batch = pl.tile.create(
            [INDEX_KEY_ROW_TILE, ROPE_DIM // 2], pl.FP32,
            target_memory=pl.MemorySpace.Vec,
        )
        payload_batch = pl.tile.full([INDEX_KEY_ROW_TILE, INDEX_KEY_BYTE_TILE], dtype=pl.UINT8, value=0)
        scale_batch = pl.tile.full([INDEX_KEY_ROW_TILE, INDEX_KEY_BYTE_TILE], dtype=pl.UINT8, value=0)
        slots_buffer = pl.tile.create([1, INDEX_KEY_SLOT_TILE], pl.INT64, target_memory=pl.MemorySpace.Vec)
        targets = pl.array.create(INDEX_KEY_ROW_TILE, pl.INT64)
        for (batch_cursor,) in pl.while_(init_values=(pl.cast(0, pl.INDEX),)):
            pl.cond(batch_cursor < num_tokens)
            for (scan_cursor, pending) in pl.while_(init_values=(batch_cursor, pl.cast(0, pl.INDEX))):
                pl.cond(scan_cursor < num_tokens and pending < INDEX_KEY_ROW_TILE)
                next_pending = pending
                slot_lane = scan_cursor % INDEX_KEY_SLOT_TILE
                if slot_lane == 0:
                    slot_count = pl.min(INDEX_KEY_SLOT_TILE, num_tokens - scan_cursor)
                    loaded_slots = pl.tile.gather_row(
                        slots_buffer, slots_matrix,
                        [0, 0], [0, scan_cursor], [1, INDEX_KEY_SLOT_TILE],
                        valid_shape=[1, slot_count],
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.S, 7)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.S, 7)
                slot_i64 = pl.tile.read(slots_buffer, [0, slot_lane])
                if slot_i64 >= 0:
                    slot = pl.cast(slot_i64, pl.INDEX)
                    if (slot // 128) % workers == worker:
                        targets[pending] = slot_i64
                        loaded_source = pl.tile.gather_row(
                            source_batch, source,
                            [pending, 0], [scan_cursor, 0], [1, INDEX_DIM],
                        )
                        loaded_cosine = pl.tile.gather_row(
                            cosine_batch, cosine,
                            [pending, 0], [scan_cursor, 0], [1, ROPE_DIM // 2],
                        )
                        loaded_sine = pl.tile.gather_row(
                            sine_batch, sine,
                            [pending, 0], [scan_cursor, 0], [1, ROPE_DIM // 2],
                        )
                        next_pending = pending + 1
                next_scan = scan_cursor + 1
                final_scan, final_pending = pl.yield_(next_scan, next_pending)
            if final_pending > 0:
                source_values = pl.reshape(source_batch, [INDEX_KEY_ROW_TILE * INDEX_DIM])
                cosine_values = pl.reshape(cosine_batch, [INDEX_KEY_ROW_TILE * (ROPE_DIM // 2)])
                sine_values = pl.reshape(sine_batch, [INDEX_KEY_ROW_TILE * (ROPE_DIM // 2)])
                payload_values = pl.reshape(payload_batch, [INDEX_KEY_ROW_TILE * INDEX_KEY_BYTE_TILE])
                scale_values = pl.reshape(scale_batch, [INDEX_KEY_ROW_TILE * INDEX_KEY_BYTE_TILE])
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 1)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 1)
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=64)
                    lower = pl.reg.active_mask(32, lanes=64)
                    one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                    cos_index = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    cos_mask = pl.reg.broadcast(31, lanes=64, dtype=pl.UINT32)
                    cos_index = pl.reg.bitwise_and(cos_index, cos_mask)
                    gamma0_bf = pl.reg.load(gamma_tile, offset=0, lanes=64)
                    gamma0 = pl.reg.convert(gamma0_bf, dtype=pl.FP32)
                    gamma1_bf = pl.reg.load(gamma_tile, offset=64, lanes=64)
                    gamma1 = pl.reg.convert(gamma1_bf, dtype=pl.FP32)
                    first_index = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                    second_index = pl.reg.broadcast(32, lanes=64, dtype=pl.INT32)
                    for row in pl.hardware_loop(final_pending):
                        cos_offset = pl.cast(row * (ROPE_DIM // 2), pl.UINT32)
                        row_cos_index = pl.reg.adds(cos_index, cos_offset, full)
                        cosv = pl.reg.gather(cosine_values, row_cos_index, full)
                        sinv = pl.reg.gather(sine_values, row_cos_index, full)

                        # Convert BF16 source values to FP32.
                        source0_bf = pl.reg.load(source_values, offset=row * INDEX_DIM, lanes=64)
                        source0 = pl.reg.convert(source0_bf, dtype=pl.FP32)
                        square0 = pl.reg.mul(source0, source0)
                        source1_bf = pl.reg.load(source_values, offset=row * INDEX_DIM + 64, lanes=64)
                        source1 = pl.reg.convert(source1_bf, dtype=pl.FP32)
                        square1 = pl.reg.mul(source1, source1)

                        # Reduce each 64-lane half before combining the two sums.
                        sum0 = pl.reg.reduce_sum(square0, full, reassoc=True)
                        sum1 = pl.reg.reduce_sum(square1, full, reassoc=True)
                        sum0_full = pl.reg.broadcast(sum0, lanes=64, dtype=pl.FP32)
                        sum1_full = pl.reg.broadcast(sum1, lanes=64, dtype=pl.FP32)
                        square_sum = pl.reg.add(sum0_full, sum1_full)
                        mean = pl.reg.muls(square_sum, 0.0078125, full)
                        shifted = pl.reg.adds(mean, INDEX_KEY_EPS, full)
                        denominator = pl.reg.sqrt(shifted)
                        inverse = pl.reg.div(one, denominator)

                        # Normalize segment 0 and round through BF16.
                        values0 = pl.reg.mul(source0, inverse)
                        values0 = pl.reg.mul(values0, gamma0)
                        values0_bf = pl.reg.convert(values0, dtype=pl.BF16, rounding="R", saturate=False)
                        values0 = pl.reg.convert(values0_bf, dtype=pl.FP32)
                        maximum0 = pl.reg.abs(values0)
                        group_max0 = pl.reg.reduce_max(maximum0, full, group_size=32)
                        maximum0 = pl.reg.group_broadcast(group_max0, lanes=64)
                        maximum0 = pl.reg.maximums(maximum0, 7.052966104933725e-38, full)
                        raw_scale0 = pl.reg.muls(maximum0, 0.16666666666666666, full)
                        scale_bits0 = pl.reg.interpret_cast(raw_scale0, dtype=pl.INT32)
                        scale_bits0 = pl.reg.adds(scale_bits0, 8388607, full)
                        exponent0 = pl.reg.shift_rights(scale_bits0, 23, full)
                        factor_bits0 = pl.reg.shift_lefts(exponent0, 23, full)
                        factor0 = pl.reg.interpret_cast(factor_bits0, dtype=pl.FP32)
                        normalized0 = pl.reg.div(values0, factor0)
                        magnitude0 = pl.reg.abs(normalized0)
                        codes0 = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                        selected0_1 = pl.reg.compares(magnitude0, 0.25, full, predicate="gt")
                        level0_1 = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_1, level0_1, codes0)
                        selected0_2 = pl.reg.compares(magnitude0, 0.75, full, predicate="ge")
                        level0_2 = pl.reg.broadcast(2, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_2, level0_2, codes0)
                        selected0_3 = pl.reg.compares(magnitude0, 1.25, full, predicate="gt")
                        level0_3 = pl.reg.broadcast(3, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_3, level0_3, codes0)
                        selected0_4 = pl.reg.compares(magnitude0, 1.75, full, predicate="ge")
                        level0_4 = pl.reg.broadcast(4, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_4, level0_4, codes0)
                        selected0_5 = pl.reg.compares(magnitude0, 2.5, full, predicate="gt")
                        level0_5 = pl.reg.broadcast(5, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_5, level0_5, codes0)
                        selected0_6 = pl.reg.compares(magnitude0, 3.5, full, predicate="ge")
                        level0_6 = pl.reg.broadcast(6, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_6, level0_6, codes0)
                        selected0_7 = pl.reg.compares(magnitude0, 5.0, full, predicate="gt")
                        level0_7 = pl.reg.broadcast(7, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_7, level0_7, codes0)
                        sign0 = pl.reg.interpret_cast(normalized0, dtype=pl.INT32)
                        sign0 = pl.reg.shift_rights(sign0, 28, full)
                        sign_mask0 = pl.reg.broadcast(8, lanes=64, dtype=pl.INT32)
                        sign0 = pl.reg.bitwise_and(sign0, sign_mask0)
                        codes0 = pl.reg.bitwise_or(codes0, sign0)
                        low0, high0 = pl.reg.dintlv(codes0, codes0, full)
                        high0 = pl.reg.shift_lefts(high0, 4, lower)
                        packed0 = pl.reg.bitwise_or(low0, high0)
                        packed0 = pl.reg.convert(packed0, dtype=pl.INT8, saturate=False)
                        packed0 = pl.reg.interpret_cast(packed0, dtype=pl.UINT8)
                        stored_payload0 = pl.reg.store(payload_values, offset=row * INDEX_KEY_BYTE_TILE, value=packed0, mask=lower)

                        # Normalize segment 1 and round through BF16.
                        values1 = pl.reg.mul(source1, inverse)
                        values1 = pl.reg.mul(values1, gamma1)
                        values1_bf = pl.reg.convert(values1, dtype=pl.BF16, rounding="R", saturate=False)
                        values1 = pl.reg.convert(values1_bf, dtype=pl.FP32)
                        # Rotate adjacent pairs in the trailing 64 lanes without FMA contraction.
                        even, odd = pl.reg.dintlv(values1, values1, full)
                        real_a = pl.reg.mul(even, cosv)
                        real_b = pl.reg.mul(odd, sinv)
                        imag_a = pl.reg.mul(even, sinv)
                        imag_b = pl.reg.mul(odd, cosv)
                        real = pl.reg.sub(real_a, real_b)
                        imag = pl.reg.add(imag_a, imag_b)
                        rotated, unused = pl.reg.intlv(real, imag, full)
                        rotated_bf = pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False)
                        rotated = pl.reg.convert(rotated_bf, dtype=pl.FP32)
                        maximum1 = pl.reg.abs(rotated)
                        group_max1 = pl.reg.reduce_max(maximum1, full, group_size=32)
                        maximum1 = pl.reg.group_broadcast(group_max1, lanes=64)
                        maximum1 = pl.reg.maximums(maximum1, 7.052966104933725e-38, full)
                        raw_scale1 = pl.reg.muls(maximum1, 0.16666666666666666, full)
                        scale_bits1 = pl.reg.interpret_cast(raw_scale1, dtype=pl.INT32)
                        scale_bits1 = pl.reg.adds(scale_bits1, 8388607, full)
                        exponent1 = pl.reg.shift_rights(scale_bits1, 23, full)
                        factor_bits1 = pl.reg.shift_lefts(exponent1, 23, full)
                        factor1 = pl.reg.interpret_cast(factor_bits1, dtype=pl.FP32)
                        normalized1 = pl.reg.div(rotated, factor1)
                        magnitude1 = pl.reg.abs(normalized1)
                        codes1 = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                        selected1_1 = pl.reg.compares(magnitude1, 0.25, full, predicate="gt")
                        level1_1 = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_1, level1_1, codes1)
                        selected1_2 = pl.reg.compares(magnitude1, 0.75, full, predicate="ge")
                        level1_2 = pl.reg.broadcast(2, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_2, level1_2, codes1)
                        selected1_3 = pl.reg.compares(magnitude1, 1.25, full, predicate="gt")
                        level1_3 = pl.reg.broadcast(3, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_3, level1_3, codes1)
                        selected1_4 = pl.reg.compares(magnitude1, 1.75, full, predicate="ge")
                        level1_4 = pl.reg.broadcast(4, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_4, level1_4, codes1)
                        selected1_5 = pl.reg.compares(magnitude1, 2.5, full, predicate="gt")
                        level1_5 = pl.reg.broadcast(5, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_5, level1_5, codes1)
                        selected1_6 = pl.reg.compares(magnitude1, 3.5, full, predicate="ge")
                        level1_6 = pl.reg.broadcast(6, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_6, level1_6, codes1)
                        selected1_7 = pl.reg.compares(magnitude1, 5.0, full, predicate="gt")
                        level1_7 = pl.reg.broadcast(7, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_7, level1_7, codes1)
                        sign1 = pl.reg.interpret_cast(normalized1, dtype=pl.INT32)
                        sign1 = pl.reg.shift_rights(sign1, 28, full)
                        sign_mask1 = pl.reg.broadcast(8, lanes=64, dtype=pl.INT32)
                        sign1 = pl.reg.bitwise_and(sign1, sign_mask1)
                        codes1 = pl.reg.bitwise_or(codes1, sign1)
                        low1, high1 = pl.reg.dintlv(codes1, codes1, full)
                        high1 = pl.reg.shift_lefts(high1, 4, lower)
                        packed1 = pl.reg.bitwise_or(low1, high1)
                        packed1 = pl.reg.convert(packed1, dtype=pl.INT8, saturate=False)
                        packed1 = pl.reg.interpret_cast(packed1, dtype=pl.UINT8)
                        stored_payload1 = pl.reg.store(stored_payload0, offset=row * INDEX_KEY_BYTE_TILE + 32, value=packed1, mask=lower)

                        # Pack four scale codes into one aligned 32-bit word.
                        exp0 = pl.reg.gather_lanes(exponent0, first_index)
                        exp1 = pl.reg.gather_lanes(exponent0, second_index)
                        exp2 = pl.reg.gather_lanes(exponent1, first_index)
                        exp3 = pl.reg.gather_lanes(exponent1, second_index)
                        exp1 = pl.reg.shift_lefts(exp1, 8, full)
                        exp2 = pl.reg.shift_lefts(exp2, 16, full)
                        exp3 = pl.reg.shift_lefts(exp3, 24, full)
                        lower_word = pl.reg.bitwise_or(exp0, exp1)
                        upper_word = pl.reg.bitwise_or(exp2, exp3)
                        scale_word = pl.reg.bitwise_or(lower_word, upper_word)
                        scale_value = pl.reg.interpret_cast(scale_word, dtype=pl.UINT8)
                        scale_mask = pl.reg.active_mask(4, lanes=256)
                        stored_scales = pl.reg.store(scale_values, offset=row * INDEX_KEY_BYTE_TILE, value=scale_value, mask=scale_mask)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                for write_row in pl.range(final_pending):
                    target = pl.cast(targets[write_row], pl.INDEX)
                    payload_row = pl.tile.slice(payload_batch, [1, INDEX_KEY_BYTE_TILE], [write_row, 0], valid_shape=[1, INDEX_DIM // 2])
                    scale_row = pl.tile.slice(scale_batch, [1, INDEX_KEY_BYTE_TILE], [write_row, 0], valid_shape=[1, _SCALE_COUNT])
                    encoded = pl.reinterpret_view(scale_row, pl.FP8E8M0)
                    pl.store(payload_row, [target, 0], cache_flat)
                    pl.store(encoded, [target, 0], scale_flat)
                    # Serialize repeated slots and adjacent four-byte scale writes.
                    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 7)
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 7)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
            next_batch_cursor = pl.yield_(final_scan)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return cache, scales


# Reindex tiling
_REINDEX_WORKERS = 32
_REINDEX_QUERY_TOKENS = 2
_REINDEX_QUERY_TILES = 3
_REINDEX_GROUP_TOKENS = _REINDEX_QUERY_TOKENS * _REINDEX_QUERY_TILES
_REINDEX_QUERY_ROWS = _REINDEX_QUERY_TOKENS * INDEX_H
_REINDEX_PANEL_ROWS = 512
# The shared metadata partitions each request in 512-key splits.
_REINDEX_METADATA_SPLIT = 512
_REINDEX_AIV_LANE_EVENT_STRIDE = 16
_REINDEX_KV_STAGES = 4
_REINDEX_POOL_ROWS = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE
_REINDEX_PANEL_BLOCKS = _REINDEX_PANEL_ROWS // CANDIDATE_BLOCK_SIZE


# Reindex metadata and routing


@pl.jit.incore(level=pl.Level.AIV)
def _copy_matrix_rows(
    source: pl.Tensor,
    target: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
):
    for row in pl.range(pl.tile.get_block_idx(), rows, pl.tile.get_block_num()):
        for column in pl.range(0, width, 256):
            count = pl.min(width - column, 256)
            values = pl.load(source, [row * width + column], [256], valid_shape=[count])
            row_values = pl.reshape(values, [1, 256])
            row_values = pl.tile.set_validshape(row_values, 1, count)
            target = pl.store(row_values, [row, column], target)
    pl.system.fence()
    return target


@pl.jit.inline(auto_scope=False)
def copy_index_metadata(matrix: pl.Tensor):
    """Materialize a packed matrix before passing it across the kernel ABI."""
    rows = pl.tensor.dim(matrix, 0)
    width = pl.tensor.dim(matrix, 1)
    linear = pl.reshape(matrix, [rows * width])
    packed = pl.create_tensor([rows, width], dtype=pl.INT32)
    with pl.spmd(32, name_hint="copy_reindex_metadata"):
        copied = _copy_matrix_rows(linear, packed, rows, width)
    return copied


@pl.jit.inline(auto_scope=False)
def score_metadata_range(metadata: pl.Tensor):
    """Combine adjacent partitions when a device has fewer than 32 MIX clusters."""
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    first = worker * 32 // workers
    stop = (worker + 1) * 32 // workers
    return (
        pl.cast(pl.read(metadata, [first, 0]), pl.INDEX),
        pl.cast(pl.read(metadata, [first, 1]), pl.INDEX),
        pl.cast(pl.read(metadata, [stop, 0]), pl.INDEX),
        pl.cast(pl.read(metadata, [stop, 1]), pl.INDEX),
    )


_DENSE = 1
_SHORT_POOL = 2
_PREFIX_POOL = 3
_PACKED_POOL = 4
_ROUTE_FLAG_ROWS = pl.dynamic("route_flag_rows")
_PREFIX_BLOCKS = CANDIDATE_TOPK_BLOCKS - 1
_ROWS_PER_PAGE = 128
_SHORT_PAGES = 128


@pl.jit.inline(auto_scope=False)
def _identity_pool(pool: pl.Tensor, token: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX]):
    mismatch = pl.cast(0, pl.INT32)
    for start in pl.range(0, count, 1024):
        live = pl.min(1024, count - start)
        values = pl.load(pool, [token, start], [1, 1024], valid_shape=[1, live])
        padded = pl.tile.fillpad(values, pad_value=pl.PadValue.zero)
        lane = pl.tile.arange(0, [1, 1024], dtype=pl.INT32)
        expected = pl.add(lane, pl.cast(start, pl.INT32))
        differs = pl.sub(padded, expected)
        error = pl.abs(pl.cast(differs, pl.FP32))
        valid = pl.tile.cmps(lane, pl.cast(live, pl.INT32), cmp_type=2)
        masked = pl.tile.select(valid, error, 0.0)
        columns = pl.col_sum(pl.reshape(masked, [128, 8]))
        for i in pl.unroll(8):
            if pl.tile.read(columns, [0, i]) != 0.0:
                mismatch = pl.cast(1, pl.INT32)
    return mismatch == 0


@pl.jit.inline(auto_scope=False)
def _valid_pages(
    table: pl.Tensor, request: pl.Scalar[pl.INDEX], page_count: pl.Scalar[pl.INDEX],
    cache_pages: pl.Scalar[pl.INT32],
):
    mismatch = pl.cast(0, pl.INT32)
    for start in pl.range(0, page_count, 128):
        live = pl.min(128, page_count - start)
        data = pl.load(table, [request, start], [1, 128], valid_shape=[1, live])
        pages = pl.tile.fillpad(data, pad_value=pl.PadValue.zero)
        too_high = pl.tile.cmps(pages, cache_pages, cmp_type=5)
        too_low = pl.tile.cmps(pages, 0, cmp_type=2)
        one = pl.tile.full([1, 128], dtype=pl.FP32, value=1.0)
        bad_high = pl.tile.select(too_high, one, 0.0)
        bad_low = pl.tile.select(too_low, one, 0.0)
        errors = pl.add(bad_high, bad_low)
        columns = pl.col_sum(pl.reshape(errors, [16, 8]))
        for i in pl.unroll(8):
            if pl.tile.read(columns, [0, i]) != 0.0:
                mismatch = pl.cast(1, pl.INT32)
    return mismatch == 0


@pl.jit.incore(level=pl.Level.AIV)
def _detect_reindex_rows(
    table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor, pool_ids: pl.Tensor, pool_counts: pl.Tensor,
    flags: pl.Out[pl.Tensor[[_ROUTE_FLAG_ROWS, 16], pl.INT32]], active: pl.Scalar[pl.INT32], cache_pages: pl.Scalar[pl.INT32],
    short: pl.Scalar[pl.INT32],
):
    worker = pl.tile.get_block_idx()
    capacity = pl.tensor.dim(pool_ids, 1)
    requests = pl.tensor.dim(table, 0)
    table_width = pl.tensor.dim(table, 1)
    if short != 0:
        mode = pl.cast(_DENSE, pl.INT32)
        for token in pl.range(worker, active, _REINDEX_WORKERS):
            if mode != _PACKED_POOL:
                request = pl.cast(pl.read(ids, [token]), pl.INDEX)
                visible = pl.cast(pl.read(lengths, [token]), pl.INDEX)
                count = pl.cast(pl.read(pool_counts, [token]), pl.INDEX)
                if request < 0 or request >= requests or visible < 0 or visible > table_width * _ROWS_PER_PAGE:
                    mode = pl.cast(_PACKED_POOL, pl.INT32)
                elif count < 0 or count > capacity:
                    mode = pl.cast(_PACKED_POOL, pl.INT32)
                else:
                    pages = (visible + _ROWS_PER_PAGE - 1) // _ROWS_PER_PAGE
                    pages_are_valid = _valid_pages(table, request, pages, cache_pages)
                    if not pages_are_valid:
                        mode = pl.cast(_PACKED_POOL, pl.INT32)
                    elif mode == _DENSE:
                        if count != (visible + 7) // 8:
                            mode = pl.cast(_SHORT_POOL, pl.INT32)
                        else:
                            is_complete = _identity_pool(pool_ids, token, count)
                            if not is_complete:
                                mode = pl.cast(_SHORT_POOL, pl.INT32)
    else:
        mode = pl.cast(_PREFIX_POOL, pl.INT32)
        if active != requests * 6 or capacity != CANDIDATE_TOPK_BLOCKS:
            mode = pl.cast(_PACKED_POOL, pl.INT32)
        for token in pl.range(worker, active, _REINDEX_WORKERS):
            if mode == _PREFIX_POOL:
                request = token // 6
                count = pl.cast(pl.read(pool_counts, [token]), pl.INDEX)
                visible = pl.cast(pl.read(lengths, [token]), pl.INDEX)
                request_id = pl.read(ids, [token])
                if request_id != request or count != CANDIDATE_TOPK_BLOCKS:
                    mode = pl.cast(_PACKED_POOL, pl.INT32)
                elif visible <= CANDIDATE_TOPK_BLOCKS * 8 or visible > table_width * _ROWS_PER_PAGE:
                    mode = pl.cast(_PACKED_POOL, pl.INT32)
                else:
                    latest = (visible - 1) // 8
                    last_page = (visible - 1) // _ROWS_PER_PAGE
                    first_length = pl.read(lengths, [request * 6])
                    physical_latest = pl.read(table, [request, last_page])
                    if last_page != (first_length - 1) // _ROWS_PER_PAGE:
                        mode = pl.cast(_PACKED_POOL, pl.INT32)
                    elif physical_latest < 0 or physical_latest >= cache_pages:
                        mode = pl.cast(_PACKED_POOL, pl.INT32)
                    elif pl.read(pool_ids, [token, _PREFIX_BLOCKS]) != latest:
                        mode = pl.cast(_PACKED_POOL, pl.INT32)
                    else:
                        valid_prefix = _identity_pool(pool_ids, token, _PREFIX_BLOCKS)
                        valid_pages = _valid_pages(table, request, _SHORT_PAGES, cache_pages)
                        if not valid_prefix or not valid_pages:
                            mode = pl.cast(_PACKED_POOL, pl.INT32)
    pl.write(flags, [worker, 0], mode)
    return flags


# Reindex TopK


@pl.jit.inline(auto_scope=False)
def _index_histogram_bin(histogram: pl.Tile[[256], pl.UINT16, pl.Mem.Vec], rank: pl.Scalar[pl.INT32]):
    selected_bin = pl.tile.create([16], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    target = pl.cast(rank, pl.UINT16)
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope():
        all_bins = pl.reg.full_mask(lanes=128)
        counts0 = pl.reg.load(histogram, 0, lanes=128)
        counts1 = pl.reg.load(histogram, 128, lanes=128)
        eligible0 = pl.reg.compares(counts0, target, all_bins, predicate="ge")
        eligible1 = pl.reg.compares(counts1, target, all_bins, predicate="ge")
        bins0 = pl.reg.interpret_cast(pl.reg.index_gen(0, lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
        bins1 = pl.reg.interpret_cast(pl.reg.index_gen(128, lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
        min0 = pl.reg.reduce_min(bins0, eligible0)
        min1 = pl.reg.reduce_min(bins1, eligible1)
        found = pl.reg.minimum(min0, min1)
        _bin = pl.reg.store(selected_bin, 0, found)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
    lower = pl.cast(pl.tile.read(selected_bin, [0]), pl.INDEX)
    before = pl.cast(0, pl.INT32)
    if lower > 0:
        before = pl.cast(pl.tile.read(histogram, [lower - 1]), pl.INT32)
    cumulative = pl.cast(pl.tile.read(histogram, [lower]), pl.INT32)
    return lower, before, cumulative


@pl.jit.inline(auto_scope=False)
def _select_positions_slow(
    keys: pl.Tile[[capacity], pl.UINT16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    high_hist: pl.Tile[[256], pl.UINT16, pl.Mem.Vec],
    dst: pl.Tile[[INDEX_TOPK], pl.UINT16, pl.Mem.Vec],
    scratch: pl.Tile[[capacity], pl.UINT16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    count: pl.Scalar[pl.INDEX],
    k: pl.constexpr,
    min_key: pl.constexpr,
    capacity: pl.constexpr,
):
    cutoff = pl.cast(min_key, pl.UINT16)
    boundary = pl.cast(65535, pl.UINT16)
    segments = count // 128
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
    if count > k:
        rank = pl.cast(count - k + 1, pl.INT32)
        high, before, _ = _index_histogram_bin(high_hist, rank)
        low_rank = pl.cast(rank - before, pl.INT32)
        high_byte = pl.cast(high, pl.UINT8)
        rank_bytes = pl.tile.reinterpret_view(keys, pl.UINT8, shape=[2 * capacity])
        low_hist = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=256)
            initial_hist = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT16)
            for step, (running,) in pl.hardware_loop(count // 256, init_values=(initial_hist,)):
                first = pl.reg.load(rank_bytes, step * 512, lanes=256)
                second = pl.reg.load(rank_bytes, step * 512 + 256, lanes=256)
                lo, hi = pl.reg.dintlv(first, second, mask)
                belongs = pl.reg.compares(hi, high_byte, mask, predicate="eq")
                histogram = pl.yield_(pl.reg.chist(running, lo, belongs))
            _hist = pl.reg.store(low_hist, 0, histogram)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
        low, _, cumulative = _index_histogram_bin(low_hist, low_rank)
        cutoff = pl.cast(high * 256 + low, pl.UINT16)
        if cutoff > min_key:
            quota = pl.cast(cumulative - low_rank + 1, pl.INDEX)
            with pl.reg_scope():
                tie_full = pl.reg.full_mask(lanes=128)
                tie_start = pl.reg.squeeze_store_init(scratch)
                for tie_step, (tie_state,) in pl.range(segments, init_values=(tie_start,)):
                    tie_key = pl.reg.load(keys, tie_step * 128, lanes=128)
                    tie_equal = pl.reg.compares(tie_key, cutoff, tie_full, predicate="eq")
                    tie_signed = pl.reg.index_gen(pl.cast(tie_step * 128, pl.INT16), lanes=128, dtype=pl.INT16)
                    tie_pos = pl.reg.interpret_cast(tie_signed, dtype=pl.UINT16)
                    tie_next_state = pl.reg.squeeze_store_step(tie_state, scratch, tie_pos, tie_equal)
                    tie_final = pl.yield_(tie_next_state)
                ties = pl.reg.squeeze_store_flush(tie_final, scratch)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
            boundary = pl.tile.read(ties, [quota - 1])
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        pick_start = pl.reg.squeeze_store_init(dst)
        for step, (state,) in pl.range(segments, init_values=(pick_start,)):
            key = pl.reg.load(keys, step * 128, lanes=128)
            finite = pl.reg.compares(key, min_key, full, predicate="gt")
            strict = pl.reg.compares(key, cutoff, finite, predicate="gt")
            equal = pl.reg.compares(key, cutoff, finite, predicate="eq")
            signed = pl.reg.index_gen(pl.cast(step * 128, pl.INT16), lanes=128, dtype=pl.INT16)
            pos = pl.reg.interpret_cast(signed, dtype=pl.UINT16)
            early = pl.reg.compares(pos, boundary, equal, predicate="le")
            keep = pl.reg.mask_or(strict, early)
            next_state = pl.reg.squeeze_store_step(state, dst, pos, keep)
            final = pl.yield_(next_state)
        selected = pl.reg.squeeze_store_flush(final, dst)
    return selected


@pl.jit.inline(auto_scope=False)
def _select_positions_with_squeeze(
    keys: pl.Tile[[capacity], pl.UINT16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    high_hist: pl.Tile[[256], pl.UINT16, pl.Mem.Vec],
    dst: pl.Tile[[INDEX_TOPK], pl.UINT16, pl.Mem.Vec],
    scratch: pl.Tile[[capacity], pl.UINT16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    count: pl.Scalar[pl.INDEX],
    k: pl.constexpr,
    min_key: pl.constexpr,
    capacity: pl.constexpr,
):
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
    bin_id = pl.cast(0, pl.INDEX)
    lower_total = pl.cast(0, pl.INT32)
    rank = pl.cast(count - k + 1, pl.INT32)
    if count > k:
        bin_id, lower_total, _ = _index_histogram_bin(high_hist, rank)
    segment_count = count // 128
    if bin_id == 0:
        selected = _select_positions_slow(keys, high_hist, dst, scratch, count, k, min_key, capacity)
    else:
        floor_key = pl.cast(bin_id * 256, pl.UINT16)
        with pl.reg_scope():
            full_large = pl.reg.full_mask(lanes=128)
            collect = pl.reg.squeeze_store_init(scratch)
            for step, (state_large,) in pl.range(segment_count, init_values=(collect,)):
                key = pl.reg.load(keys, step * 128, lanes=128)
                valid = pl.reg.compares(key, floor_key, full_large, predicate="ge")
                idx = pl.reg.interpret_cast(pl.reg.index_gen(pl.cast(step * 128, pl.INT16), lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
                next_collect = pl.reg.squeeze_store_step(state_large, scratch, idx, valid)
                collected = pl.yield_(next_collect)
            shortlist = pl.reg.squeeze_store_flush(collected, scratch)
        pl.system.barrier(pipe=pl.PipeType.V)
        kept = pl.cast(count, pl.INT32) - lower_total
        short_count = (kept + 255) // 256
        low_hist = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        short_keys = pl.tile.create([capacity], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        high_byte = pl.cast(bin_id, pl.UINT8)
        with pl.reg_scope():
            full16 = pl.reg.full_mask(lanes=128)
            full8 = pl.reg.full_mask(lanes=256)
            bad = pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16)
            initial_hist = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT16)
            for step, (running,) in pl.hardware_loop(short_count, init_values=(initial_hist,)):
                begin = step * 256
                first = pl.reg.load(shortlist, begin, lanes=128)
                second = pl.reg.load(shortlist, begin + 128, lanes=128)
                live0 = pl.reg.active_mask(pl.min(128, kept - begin), lanes=128)
                live1 = pl.reg.active_mask(pl.max(0, pl.min(128, kept - begin - 128)), lanes=128)
                key0 = pl.reg.select(live0, pl.reg.gather(keys, first, live0), bad)
                key1 = pl.reg.select(live1, pl.reg.gather(keys, second, live1), bad)
                _stored0 = pl.reg.store(short_keys, begin, key0)
                _stored1 = pl.reg.store(short_keys, begin + 128, key1)
                low, high = pl.reg.dintlv(pl.reg.interpret_cast(key0, dtype=pl.UINT8),
                                         pl.reg.interpret_cast(key1, dtype=pl.UINT8), full8)
                belongs = pl.reg.compares(high, high_byte, full8, predicate="eq")
                hist = pl.yield_(pl.reg.chist(running, low, belongs))
            _out = pl.reg.store(low_hist, 0, hist)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
        low_rank = rank - lower_total
        low, before, cumulative = _index_histogram_bin(low_hist, low_rank)
        cutoff = pl.cast(bin_id * 256 + low, pl.UINT16)
        boundary = pl.cast(65535, pl.UINT16)
        if low_rank - before > 1:
            ties = pl.tile.create([capacity], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            quota = pl.cast(cumulative - low_rank + 1, pl.INDEX)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=128)
                start = pl.reg.squeeze_store_init(ties)
                for step, (state,) in pl.range(short_count * 2, init_values=(start,)):
                    key = pl.reg.load(short_keys, step * 128, lanes=128)
                    flags = pl.reg.compares(key, cutoff, full, predicate="eq")
                    idx = pl.reg.load(shortlist, step * 128, lanes=128)
                    next_tie = pl.reg.squeeze_store_step(state, ties, idx, flags)
                    final = pl.yield_(next_tie)
                indices = pl.reg.squeeze_store_flush(final, ties)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
            boundary = pl.tile.read(indices, [quota - 1])
        with pl.reg_scope():
            final_mask = pl.reg.full_mask(lanes=128)
            pick_start = pl.reg.squeeze_store_init(dst)
            for pick_step, (pick_state,) in pl.range(short_count * 2, init_values=(pick_start,)):
                pick_key = pl.reg.load(short_keys, pick_step * 128, lanes=128)
                pick_idx = pl.reg.load(shortlist, pick_step * 128, lanes=128)
                gt = pl.reg.compares(pick_key, cutoff, final_mask, predicate="gt")
                eq = pl.reg.compares(pick_key, cutoff, final_mask, predicate="eq")
                early = pl.reg.compares(pick_idx, boundary, eq, predicate="le")
                keep = pl.reg.mask_or(gt, early)
                next_pick = pl.reg.squeeze_store_step(pick_state, dst, pick_idx, keep)
                pick_final = pl.yield_(next_pick)
            selected = pl.reg.squeeze_store_flush(pick_final, dst)
    return selected


@pl.jit.inline(auto_scope=False)
def _index_prefix_histogram_bin(histogram: pl.Tile[[256], pl.UINT16, pl.Mem.Vec], rank: pl.Scalar[pl.INT32]):
    lower = pl.cast(0, pl.INDEX)
    upper = pl.cast(255, pl.INDEX)
    for _ in pl.range(8):
        mid = (lower + upper) // 2
        cumulative = pl.cast(pl.tile.read(histogram, [mid]), pl.INT32)
        if cumulative >= rank:
            upper = mid
        else:
            lower = mid + 1
    before = pl.cast(0, pl.INT32)
    if lower > 0:
        before = pl.cast(pl.tile.read(histogram, [lower - 1]), pl.INT32)
    cumulative = pl.cast(pl.tile.read(histogram, [lower]), pl.INT32)
    return lower, before, cumulative


@pl.jit.inline(auto_scope=False)
def select_prefix_positions(
    keys: pl.Tile[[capacity], pl.UINT16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    high_hist: pl.Tile[[256], pl.UINT16, pl.Mem.Vec],
    dst: pl.Tile[[INDEX_TOPK], pl.UINT16, pl.Mem.Vec],
    scratch: pl.Tile[[capacity], pl.UINT16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    count: pl.Scalar[pl.INDEX],
    k: pl.constexpr,
    min_key: pl.constexpr,
    capacity: pl.constexpr,
):
    cutoff = pl.cast(min_key, pl.UINT16)
    boundary = pl.cast(65535, pl.UINT16)
    segments = count // 128
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
    if count > k:
        rank = pl.cast(count - k + 1, pl.INT32)
        high, before, _ = _index_prefix_histogram_bin(high_hist, rank)
        low_rank = pl.cast(rank - before, pl.INT32)
        high_byte = pl.cast(high, pl.UINT8)
        rank_bytes = pl.tile.reinterpret_view(keys, pl.UINT8, shape=[2 * capacity])
        low_hist = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=256)
            initial_hist = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT16)
            for step, (running,) in pl.hardware_loop(count // 256, init_values=(initial_hist,)):
                first = pl.reg.load(rank_bytes, step * 512, lanes=256)
                second = pl.reg.load(rank_bytes, step * 512 + 256, lanes=256)
                lo, hi = pl.reg.dintlv(first, second, mask)
                belongs = pl.reg.compares(hi, high_byte, mask, predicate="eq")
                histogram = pl.yield_(pl.reg.chist(running, lo, belongs))
            _hist = pl.reg.store(low_hist, 0, histogram)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
        low, _, cumulative = _index_prefix_histogram_bin(low_hist, low_rank)
        cutoff = pl.cast(high * 256 + low, pl.UINT16)
        if cutoff > min_key:
            quota = pl.cast(cumulative - low_rank + 1, pl.INDEX)
            with pl.reg_scope():
                tie_full = pl.reg.full_mask(lanes=128)
                tie_start = pl.reg.squeeze_store_init(scratch)
                for tie_step, (tie_state,) in pl.range(segments, init_values=(tie_start,)):
                    tie_key = pl.reg.load(keys, tie_step * 128, lanes=128)
                    tie_equal = pl.reg.compares(tie_key, cutoff, tie_full, predicate="eq")
                    tie_signed = pl.reg.index_gen(pl.cast(tie_step * 128, pl.INT16), lanes=128, dtype=pl.INT16)
                    tie_pos = pl.reg.interpret_cast(tie_signed, dtype=pl.UINT16)
                    tie_next_state = pl.reg.squeeze_store_step(tie_state, scratch, tie_pos, tie_equal)
                    tie_final = pl.yield_(tie_next_state)
                ties = pl.reg.squeeze_store_flush(tie_final, scratch)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
            boundary = pl.tile.read(ties, [quota - 1])
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        pick_start = pl.reg.squeeze_store_init(dst)
        for step, (state,) in pl.range(segments, init_values=(pick_start,)):
            key = pl.reg.load(keys, step * 128, lanes=128)
            finite = pl.reg.compares(key, min_key, full, predicate="gt")
            strict = pl.reg.compares(key, cutoff, finite, predicate="gt")
            equal = pl.reg.compares(key, cutoff, finite, predicate="eq")
            signed = pl.reg.index_gen(pl.cast(step * 128, pl.INT16), lanes=128, dtype=pl.INT16)
            pos = pl.reg.interpret_cast(signed, dtype=pl.UINT16)
            early = pl.reg.compares(pos, boundary, equal, predicate="le")
            keep = pl.reg.mask_or(strict, early)
            next_state = pl.reg.squeeze_store_step(state, dst, pos, keep)
            final = pl.yield_(next_state)
        selected = pl.reg.squeeze_store_flush(final, dst)
    return selected


@pl.jit.inline(auto_scope=False)
def _select_vector(
    keys: pl.Tile[[_REINDEX_POOL_ROWS], pl.UINT16, pl.Mem.Vec],
    high_hist: pl.Tile[[256], pl.UINT16, pl.Mem.Vec],
    positions: pl.Tile[[INDEX_TOPK], pl.UINT16, pl.Mem.Vec],
    scratch: pl.Tile[[_REINDEX_POOL_ROWS], pl.UINT16, pl.Mem.Vec],
    count: pl.Scalar[pl.INDEX],
    auto_vf_sync: pl.constexpr,
):
    threshold = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    high_threshold = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    boundary_tile = pl.tile.create([128], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    low_hist = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    bytes_view = pl.tile.reinterpret_view(keys, pl.UINT8, shape=[2 * _REINDEX_POOL_ROWS])
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        all_bytes = pl.reg.full_mask(lanes=256)
        rank = pl.reg.broadcast(pl.cast(count - INDEX_TOPK + 1, pl.UINT16), lanes=128, dtype=pl.UINT16)
        first = pl.reg.load(high_hist, 0, lanes=128)
        second = pl.reg.load(high_hist, 128, lanes=128)
        full = pl.reg.full_mask(lanes=128)
        indices0 = pl.reg.interpret_cast(pl.reg.index_gen(0, lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
        indices1 = pl.reg.interpret_cast(pl.reg.index_gen(128, lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
        min0 = pl.reg.select(pl.reg.compare(first, rank, full, predicate="ge"), indices0,
                             pl.reg.broadcast(65535, lanes=128, dtype=pl.UINT16))
        min1 = pl.reg.select(pl.reg.compare(second, rank, full, predicate="ge"), indices1,
                             pl.reg.broadcast(65535, lanes=128, dtype=pl.UINT16))
        lowest = pl.reg.reduce_min(pl.reg.minimum(min0, min1, full), full)
        bin_id = pl.reg.broadcast(lowest, lanes=128, dtype=pl.UINT16)
        before0 = pl.reg.select(pl.reg.compare(indices0, bin_id, full, predicate="lt"), first,
                                pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16))
        before1 = pl.reg.select(pl.reg.compare(indices1, bin_id, full, predicate="lt"), second,
                                pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16))
        before = pl.reg.broadcast(pl.reg.reduce_max(pl.reg.maximum(before0, before1, full), full),
                                  lanes=128, dtype=pl.UINT16)
        high = bin_id
        local_rank = pl.reg.sub(rank, before, full)
        _high = pl.reg.store(high_threshold, 0, high)
        _rank = pl.reg.store(high_threshold, 128, local_rank)
        high_bits = pl.reg.interpret_cast(high, dtype=pl.UINT8)
        prefix, _ = pl.reg.dintlv(high_bits, high_bits, all_bytes)
        empty = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT16)
        for step, (even, odd) in pl.hardware_loop(count // 512, init_values=(empty, empty)):
            start = step * 1024
            lo0, hi0 = pl.reg.dintlv(pl.reg.load(bytes_view, start, lanes=256),
                                    pl.reg.load(bytes_view, start + 256, lanes=256), all_bytes)
            lo1, hi1 = pl.reg.dintlv(pl.reg.load(bytes_view, start + 512, lanes=256),
                                    pl.reg.load(bytes_view, start + 768, lanes=256), all_bytes)
            row0 = pl.reg.compare(hi0, prefix, all_bytes, predicate="eq")
            row1 = pl.reg.compare(hi1, prefix, all_bytes, predicate="eq")
            running0, running1 = pl.yield_(pl.reg.chist(even, lo0, row0), pl.reg.chist(odd, lo1, row1))
        combined = pl.reg.add(running0, running1, pl.reg.full_mask(lanes=256))
        _hist = pl.reg.store(low_hist, 0, combined)
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        high = pl.reg.load(high_threshold, 0, lanes=128)
        rank = pl.reg.load(high_threshold, 128, lanes=128)
        first = pl.reg.load(low_hist, 0, lanes=128)
        second = pl.reg.load(low_hist, 128, lanes=128)
        full = pl.reg.full_mask(lanes=128)
        indices0 = pl.reg.interpret_cast(pl.reg.index_gen(0, lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
        indices1 = pl.reg.interpret_cast(pl.reg.index_gen(128, lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
        min0 = pl.reg.select(pl.reg.compare(first, rank, full, predicate="ge"), indices0,
                             pl.reg.broadcast(65535, lanes=128, dtype=pl.UINT16))
        min1 = pl.reg.select(pl.reg.compare(second, rank, full, predicate="ge"), indices1,
                             pl.reg.broadcast(65535, lanes=128, dtype=pl.UINT16))
        lowest = pl.reg.reduce_min(pl.reg.minimum(min0, min1, full), full)
        bin_id = pl.reg.broadcast(lowest, lanes=128, dtype=pl.UINT16)
        count0 = pl.reg.select(pl.reg.compare(indices0, bin_id, full, predicate="eq"), first,
                               pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16))
        count1 = pl.reg.select(pl.reg.compare(indices1, bin_id, full, predicate="eq"), second,
                               pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16))
        through = pl.reg.broadcast(pl.reg.reduce_max(pl.reg.maximum(count0, count1, full), full),
                                   lanes=128, dtype=pl.UINT16)
        low = bin_id
        residual = pl.reg.sub(through, rank, full)
        cutoff = pl.reg.bitwise_or(pl.reg.shift_lefts(high, 8, full), low, full)
        _key = pl.reg.store(threshold, 0, cutoff)
        _quota = pl.reg.store(threshold, 128, residual)
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope(auto_sync=auto_vf_sync):
        # The rank loads and the sequential tie stream use disjoint UB ranges.
        if not auto_vf_sync:
            pl.reg.mem_bar("VV_ALL")
        full = pl.reg.full_mask(lanes=128)
        cutoff = pl.reg.load(threshold, 0, lanes=128)
        collected = pl.reg.squeeze_store_init(scratch)
        for step, (state,) in pl.range(count // 128, init_values=(collected,)):
            key = pl.reg.load(keys, step * 128, lanes=128)
            tie = pl.reg.compare(key, cutoff, full, predicate="eq")
            pos = pl.reg.interpret_cast(pl.reg.index_gen(pl.cast(step * 128, pl.INT16), lanes=128, dtype=pl.INT16),
                                        dtype=pl.UINT16)
            updated = pl.reg.squeeze_store_step(state, scratch, pos, tie)
            ties_done = pl.yield_(updated)
        ties = pl.reg.squeeze_store_flush(ties_done, scratch)
        if not auto_vf_sync:
            pl.reg.mem_bar("VV_ALL")
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        residual = pl.reg.load(threshold, 128, lanes=128)
        _boundary = pl.reg.store(boundary_tile, 0, pl.reg.gather(ties, residual, full))
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope(auto_sync=auto_vf_sync):
        # Order the boundary and output initialization before the output stream.
        if not auto_vf_sync:
            pl.reg.mem_bar("VV_ALL")
        full = pl.reg.full_mask(lanes=128)
        cutoff = pl.reg.load(threshold, 0, lanes=128)
        boundary = pl.reg.load(boundary_tile, 0, lanes=128)
        packed = pl.reg.squeeze_store_init(positions)
        for step, (pick_state,) in pl.range(count // 128, init_values=(packed,)):
            key = pl.reg.load(keys, step * 128, lanes=128)
            valid = pl.reg.compares(key, 127, full, predicate="gt")
            gt = pl.reg.compare(key, cutoff, valid, predicate="gt")
            eq = pl.reg.compare(key, cutoff, valid, predicate="eq")
            pos = pl.reg.interpret_cast(pl.reg.index_gen(pl.cast(step * 128, pl.INT16), lanes=128, dtype=pl.INT16),
                                        dtype=pl.UINT16)
            early = pl.reg.compare(pos, boundary, eq, predicate="le")
            keep = pl.reg.mask_or(gt, early)
            updated = pl.reg.squeeze_store_step(pick_state, positions, pos, keep)
            done = pl.yield_(updated)
        selected = pl.reg.squeeze_store_flush(done, positions)
        if not auto_vf_sync:
            pl.reg.mem_bar("VV_ALL")
    return selected


# Short and Dense Reindex


@pl.jit.inline(auto_scope=False)
def _short_physical_page(
    table: pl.Tensor,
    request: pl.Scalar[pl.INT32],
    page: pl.Scalar[pl.INDEX],
    last_page: pl.Scalar[pl.INDEX],
    cache_pages: pl.Scalar[pl.INDEX],
):
    physical = pl.cast(pl.read(table, [request, pl.min(page, last_page)]), pl.INDEX)
    return pl.min(pl.max(0, physical), cache_pages - 1)


@pl.jit.inline(auto_scope=False)
def _reduce_short_panel(
    dots: pl.Tile[[mailbox_slots * _REINDEX_QUERY_ROWS * _REINDEX_PANEL_ROWS], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    weights: pl.Tile[[_REINDEX_GROUP_TOKENS * INDEX_H], pl.BF16, pl.Mem.Vec],
    slot: pl.Scalar[pl.INDEX],
    token: pl.Scalar[pl.INDEX],
    paired: pl.constexpr, mailbox_slots: pl.constexpr,
):
    result: pl.Tile[[2, _REINDEX_PANEL_ROWS], pl.UINT16, pl.MemRef("idx_score_out"), pl.Mem.Vec] = pl.tile.create(
        [2, _REINDEX_PANEL_ROWS], dtype=pl.UINT16, target_memory=pl.Mem.Vec,
    )
    rows = pl.reshape(result, [2 * _REINDEX_PANEL_ROWS])
    with pl.reg_scope():
        zero = pl.reg.broadcast(0.0, lanes=128, dtype=pl.BF16)
        rank_mask = pl.reg.full_mask(lanes=128)
        sign_bit = pl.reg.broadcast(32768, lanes=128, dtype=pl.UINT16)
        if paired:
            for head, (sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7) in pl.hardware_loop(
                INDEX_H, init_values=(zero, zero, zero, zero, zero, zero, zero, zero),
            ):
                offset = (slot * _REINDEX_QUERY_ROWS + head) * _REINDEX_PANEL_ROWS
                next_offset = offset + INDEX_H * _REINDEX_PANEL_ROWS
                scalar0 = pl.reg.load(weights, token * INDEX_H + head, lanes=1)
                scalar1 = pl.reg.load(weights, (token + 1) * INDEX_H + head, lanes=1)
                weight0 = pl.reg.broadcast(scalar0, lanes=128, dtype=pl.BF16)
                weight1 = pl.reg.broadcast(scalar1, lanes=128, dtype=pl.BF16)
                dot0 = pl.reg.load(dots, offset + 0, lanes=128)
                dot1 = pl.reg.load(dots, offset + 128, lanes=128)
                dot2 = pl.reg.load(dots, offset + 256, lanes=128)
                dot3 = pl.reg.load(dots, offset + 384, lanes=128)
                dot4 = pl.reg.load(dots, next_offset + 0, lanes=128)
                dot5 = pl.reg.load(dots, next_offset + 128, lanes=128)
                dot6 = pl.reg.load(dots, next_offset + 256, lanes=128)
                dot7 = pl.reg.load(dots, next_offset + 384, lanes=128)
                out0, out1, out2, out3, out4, out5, out6, out7 = pl.yield_(
                    pl.reg.mula(sum0, pl.reg.maximum(dot0, zero), weight0),
                    pl.reg.mula(sum1, pl.reg.maximum(dot1, zero), weight0),
                    pl.reg.mula(sum2, pl.reg.maximum(dot2, zero), weight0),
                    pl.reg.mula(sum3, pl.reg.maximum(dot3, zero), weight0),
                    pl.reg.mula(sum4, pl.reg.maximum(dot4, zero), weight1),
                    pl.reg.mula(sum5, pl.reg.maximum(dot5, zero), weight1),
                    pl.reg.mula(sum6, pl.reg.maximum(dot6, zero), weight1),
                    pl.reg.mula(sum7, pl.reg.maximum(dot7, zero), weight1),
                )
            bits0 = pl.reg.interpret_cast(out0, dtype=pl.UINT16)
            signed0 = pl.reg.interpret_cast(bits0, dtype=pl.INT16)
            negative0 = pl.reg.interpret_cast(pl.reg.shift_rights(signed0, 15, rank_mask), dtype=pl.UINT16)
            rank0 = pl.reg.bitwise_xor(bits0, pl.reg.bitwise_or(sign_bit, negative0, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 0, rank0)
            bits1 = pl.reg.interpret_cast(out1, dtype=pl.UINT16)
            signed1 = pl.reg.interpret_cast(bits1, dtype=pl.INT16)
            negative1 = pl.reg.interpret_cast(pl.reg.shift_rights(signed1, 15, rank_mask), dtype=pl.UINT16)
            rank1 = pl.reg.bitwise_xor(bits1, pl.reg.bitwise_or(sign_bit, negative1, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 128, rank1)
            bits2 = pl.reg.interpret_cast(out2, dtype=pl.UINT16)
            signed2 = pl.reg.interpret_cast(bits2, dtype=pl.INT16)
            negative2 = pl.reg.interpret_cast(pl.reg.shift_rights(signed2, 15, rank_mask), dtype=pl.UINT16)
            rank2 = pl.reg.bitwise_xor(bits2, pl.reg.bitwise_or(sign_bit, negative2, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 256, rank2)
            bits3 = pl.reg.interpret_cast(out3, dtype=pl.UINT16)
            signed3 = pl.reg.interpret_cast(bits3, dtype=pl.INT16)
            negative3 = pl.reg.interpret_cast(pl.reg.shift_rights(signed3, 15, rank_mask), dtype=pl.UINT16)
            rank3 = pl.reg.bitwise_xor(bits3, pl.reg.bitwise_or(sign_bit, negative3, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 384, rank3)
            bits4 = pl.reg.interpret_cast(out4, dtype=pl.UINT16)
            signed4 = pl.reg.interpret_cast(bits4, dtype=pl.INT16)
            negative4 = pl.reg.interpret_cast(pl.reg.shift_rights(signed4, 15, rank_mask), dtype=pl.UINT16)
            rank4 = pl.reg.bitwise_xor(bits4, pl.reg.bitwise_or(sign_bit, negative4, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 512, rank4)
            bits5 = pl.reg.interpret_cast(out5, dtype=pl.UINT16)
            signed5 = pl.reg.interpret_cast(bits5, dtype=pl.INT16)
            negative5 = pl.reg.interpret_cast(pl.reg.shift_rights(signed5, 15, rank_mask), dtype=pl.UINT16)
            rank5 = pl.reg.bitwise_xor(bits5, pl.reg.bitwise_or(sign_bit, negative5, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 640, rank5)
            bits6 = pl.reg.interpret_cast(out6, dtype=pl.UINT16)
            signed6 = pl.reg.interpret_cast(bits6, dtype=pl.INT16)
            negative6 = pl.reg.interpret_cast(pl.reg.shift_rights(signed6, 15, rank_mask), dtype=pl.UINT16)
            rank6 = pl.reg.bitwise_xor(bits6, pl.reg.bitwise_or(sign_bit, negative6, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 768, rank6)
            bits7 = pl.reg.interpret_cast(out7, dtype=pl.UINT16)
            signed7 = pl.reg.interpret_cast(bits7, dtype=pl.INT16)
            negative7 = pl.reg.interpret_cast(pl.reg.shift_rights(signed7, 15, rank_mask), dtype=pl.UINT16)
            rank7 = pl.reg.bitwise_xor(bits7, pl.reg.bitwise_or(sign_bit, negative7, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 896, rank7)
        else:
            for head, (sum0, sum1, sum2, sum3) in pl.hardware_loop(
                INDEX_H, init_values=(zero, zero, zero, zero),
            ):
                offset = (slot * _REINDEX_QUERY_ROWS + head) * _REINDEX_PANEL_ROWS
                scalar = pl.reg.load(weights, token * INDEX_H + head, lanes=1)
                weight = pl.reg.broadcast(scalar, lanes=128, dtype=pl.BF16)
                dot0 = pl.reg.load(dots, offset + 0, lanes=128)
                dot1 = pl.reg.load(dots, offset + 128, lanes=128)
                dot2 = pl.reg.load(dots, offset + 256, lanes=128)
                dot3 = pl.reg.load(dots, offset + 384, lanes=128)
                out0, out1, out2, out3 = pl.yield_(
                    pl.reg.mula(sum0, pl.reg.maximum(dot0, zero), weight),
                    pl.reg.mula(sum1, pl.reg.maximum(dot1, zero), weight),
                    pl.reg.mula(sum2, pl.reg.maximum(dot2, zero), weight),
                    pl.reg.mula(sum3, pl.reg.maximum(dot3, zero), weight),
                )
            bits0 = pl.reg.interpret_cast(out0, dtype=pl.UINT16)
            signed0 = pl.reg.interpret_cast(bits0, dtype=pl.INT16)
            negative0 = pl.reg.interpret_cast(pl.reg.shift_rights(signed0, 15, rank_mask), dtype=pl.UINT16)
            rank0 = pl.reg.bitwise_xor(bits0, pl.reg.bitwise_or(sign_bit, negative0, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 0, rank0)
            bits1 = pl.reg.interpret_cast(out1, dtype=pl.UINT16)
            signed1 = pl.reg.interpret_cast(bits1, dtype=pl.INT16)
            negative1 = pl.reg.interpret_cast(pl.reg.shift_rights(signed1, 15, rank_mask), dtype=pl.UINT16)
            rank1 = pl.reg.bitwise_xor(bits1, pl.reg.bitwise_or(sign_bit, negative1, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 128, rank1)
            bits2 = pl.reg.interpret_cast(out2, dtype=pl.UINT16)
            signed2 = pl.reg.interpret_cast(bits2, dtype=pl.INT16)
            negative2 = pl.reg.interpret_cast(pl.reg.shift_rights(signed2, 15, rank_mask), dtype=pl.UINT16)
            rank2 = pl.reg.bitwise_xor(bits2, pl.reg.bitwise_or(sign_bit, negative2, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 256, rank2)
            bits3 = pl.reg.interpret_cast(out3, dtype=pl.UINT16)
            signed3 = pl.reg.interpret_cast(bits3, dtype=pl.INT16)
            negative3 = pl.reg.interpret_cast(pl.reg.shift_rights(signed3, 15, rank_mask), dtype=pl.UINT16)
            rank3 = pl.reg.bitwise_xor(bits3, pl.reg.bitwise_or(sign_bit, negative3, rank_mask), rank_mask)
            rows = pl.reg.store(rows, 384, rank3)
    return pl.reshape(rows, [2, _REINDEX_PANEL_ROWS])


@pl.jit.inline(auto_scope=False)
def _send_short_dot(
    dot: pl.Tile[[_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.FP32, pl.Mem.Acc],
    mailbox: pl.Tile[[_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.BF16, pl.Mem.Vec],
    owner: pl.Scalar[pl.INDEX],
    event: pl.Scalar[pl.INT32],
    acc_slot: pl.Scalar[pl.INDEX],
):
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, acc_slot, core_type=pl.KernelType.AIC)
    if owner == 0:
        pl.system.wait_intra_block(
            pl.cast(event + 1, pl.INT32), pipe=pl.PipeType.FIX,
            core_type=pl.KernelType.AIC,
        )
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, acc_slot, core_type=pl.KernelType.AIC)
        pl.tpush_to_aiv(dot, split=0, dst=mailbox, aiv_subblockid=0)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot, core_type=pl.KernelType.AIC)
        pl.system.set_intra_block(
            event, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC,
        )
    else:
        pl.system.wait_intra_block(
            pl.cast(event + _REINDEX_AIV_LANE_EVENT_STRIDE + 1, pl.INT32), pipe=pl.PipeType.FIX,
            core_type=pl.KernelType.AIC,
        )
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, acc_slot, core_type=pl.KernelType.AIC)
        pl.tpush_to_aiv(dot, split=0, dst=mailbox, aiv_subblockid=1)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot, core_type=pl.KernelType.AIC)
        pl.system.set_intra_block(
            pl.cast(event + _REINDEX_AIV_LANE_EVENT_STRIDE, pl.INT32), pipe=pl.PipeType.FIX,
            core_type=pl.KernelType.AIC,
        )


@pl.jit.incore(level=pl.Level.AIC)
def _score_short_cube(
    query: pl.Tensor, query_scale: pl.Tensor, key: pl.Tensor, key_scale: pl.Tensor, table: pl.Tensor, request_ids: pl.Tensor,
    lengths: pl.Tensor, metadata: pl.Tensor, active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, mailbox_slots: pl.constexpr,
):
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    page_rows = pl.tensor.dim(key, 1)
    cache_pages = pl.tensor.dim(key, 0)
    total_rows = cache_pages * page_rows
    flat_keys = pl.tensor.view(key, [total_rows, INDEX_DIM // 2])
    flat_scales = pl.tensor.view(key_scale, [total_rows, _SCALE_COUNT], layout=pl.MX_A_ND)
    query_rows = pl.tensor.dim(query, 0) * INDEX_H
    packed_query = pl.tensor.view(query, [query_rows, INDEX_DIM // 2])
    query_scales = pl.tensor.view(query_scale, [query_rows, _SCALE_COUNT], layout=pl.MX_A_ND)
    worker = pl.tile.get_block_idx()
    if worker >= 32:
        active = pl.cast(0, pl.INT32)
        worker = pl.cast(31, pl.INDEX)
    run_begin, first_split, end_run, end_split = score_metadata_range(metadata)
    max_visible = pl.tensor.dim(table, 1) * page_rows
    request_count = pl.tensor.dim(table, 0)
    while run_begin < active and run_begin <= end_run:
        request = pl.read(request_ids, [run_begin])
        run_end = run_begin
        visible = pl.cast(0, pl.INDEX)
        same_request = True
        while run_end < active and same_request:
            same_request = pl.read(request_ids, [run_end]) == request
            if same_request:
                visible = pl.max(visible, pl.min(max_visible, pl.cast(pl.read(lengths, [run_end]), pl.INDEX)))
                run_end = run_end + 1
        first_panel = first_split * (_REINDEX_METADATA_SPLIT // _REINDEX_PANEL_ROWS)
        last_panel = (visible + _REINDEX_PANEL_ROWS - 1) // _REINDEX_PANEL_ROWS
        if run_begin == end_run:
            last_panel = pl.min(last_panel, end_split * (_REINDEX_METADATA_SPLIT // _REINDEX_PANEL_ROWS))
        if first_panel < last_panel and 0 <= request and request < request_count and cache_pages > 0:
            last_page64 = (visible - 1) // 64
            last_page128 = (visible - 1) // 128
            for q_begin in pl.range(run_begin, run_end, _REINDEX_GROUP_TOKENS):
                q_end = pl.min(run_end, q_begin + _REINDEX_GROUP_TOKENS)
                q_count = q_end - q_begin
                tile_count = (q_count + _REINDEX_QUERY_TOKENS - 1) // _REINDEX_QUERY_TOKENS

                query_start0 = q_begin
                query_start1 = pl.min(q_begin + _REINDEX_QUERY_TOKENS, q_end - 1)
                query_start2 = pl.min(q_begin + 2 * _REINDEX_QUERY_TOKENS, q_end - 1)
                token_count0 = pl.max(0, pl.min(_REINDEX_QUERY_TOKENS, q_count - 0 * _REINDEX_QUERY_TOKENS))
                query_bytes0: pl.Tile[
                    [_REINDEX_QUERY_ROWS, INDEX_DIM // 2], pl.UINT8, pl.MemRef("qli_query_bytes_0"), pl.Mem.Mat,
                ] = pl.tile.load(
                    packed_query, [query_start0 * INDEX_H, 0], [_REINDEX_QUERY_ROWS, INDEX_DIM // 2],
                    valid_shape=[token_count0 * INDEX_H, INDEX_DIM // 2], target_memory=pl.Mem.Mat,
                )
                token_count1 = pl.max(0, pl.min(_REINDEX_QUERY_TOKENS, q_count - 1 * _REINDEX_QUERY_TOKENS))
                query_bytes1: pl.Tile[
                    [_REINDEX_QUERY_ROWS, INDEX_DIM // 2], pl.UINT8, pl.MemRef("qli_query_bytes_1"), pl.Mem.Mat,
                ] = pl.tile.load(
                    packed_query, [query_start1 * INDEX_H, 0], [_REINDEX_QUERY_ROWS, INDEX_DIM // 2],
                    valid_shape=[token_count1 * INDEX_H, INDEX_DIM // 2], target_memory=pl.Mem.Mat,
                )
                token_count2 = pl.max(0, pl.min(_REINDEX_QUERY_TOKENS, q_count - 2 * _REINDEX_QUERY_TOKENS))
                query_bytes2: pl.Tile[
                    [_REINDEX_QUERY_ROWS, INDEX_DIM // 2], pl.UINT8, pl.MemRef("qli_query_bytes_2"), pl.Mem.Mat,
                ] = pl.tile.load(
                    packed_query, [query_start2 * INDEX_H, 0], [_REINDEX_QUERY_ROWS, INDEX_DIM // 2],
                    valid_shape=[token_count2 * INDEX_H, INDEX_DIM // 2], target_memory=pl.Mem.Mat,
                )
                scale_mat = pl.tile.load(
                    query_scales, [q_begin * INDEX_H, 0], [_REINDEX_QUERY_TILES * _REINDEX_QUERY_ROWS, _SCALE_COUNT],
                    valid_shape=[q_count * INDEX_H, _SCALE_COUNT], target_memory=pl.Mem.Mat,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                query_mat0: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_bytes_0"), pl.Mem.Mat,
                ] = pl.tile.create([_REINDEX_QUERY_ROWS // 2, INDEX_DIM], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat)
                # Keep the live query scale bindings on distinct L0A allocations.
                left0: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_left_0"), pl.Mem.Left,
                ] = pl.tile.move(
                    pl.set_validshape(query_mat0, _REINDEX_QUERY_ROWS // 2, INDEX_DIM), target_memory=pl.Mem.Left,
                )
                query_mat1: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_bytes_1"), pl.Mem.Mat,
                ] = pl.tile.create([_REINDEX_QUERY_ROWS // 2, INDEX_DIM], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat)
                left1: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_left_1"), pl.Mem.Left,
                ] = pl.tile.move(
                    pl.set_validshape(query_mat1, _REINDEX_QUERY_ROWS // 2, INDEX_DIM), target_memory=pl.Mem.Left,
                )
                query_mat2: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_bytes_2"), pl.Mem.Mat,
                ] = pl.tile.create([_REINDEX_QUERY_ROWS // 2, INDEX_DIM], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat)
                left2: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_left_2"), pl.Mem.Left,
                ] = pl.tile.move(
                    pl.set_validshape(query_mat2, _REINDEX_QUERY_ROWS // 2, INDEX_DIM), target_memory=pl.Mem.Left,
                )
                scale_mat = pl.set_validshape(scale_mat, _REINDEX_QUERY_TILES * _REINDEX_QUERY_ROWS, _SCALE_COUNT)
                scale0: pl.Tile[
                    [_REINDEX_QUERY_ROWS, _SCALE_COUNT], pl.FP8E8M0,
                    pl.MemRef("qli_query_scale", slots=3)[0], pl.Mem.LeftScale,
                ] = pl.tile.extract(
                    scale_mat, 0 * _REINDEX_QUERY_ROWS, 0, [_REINDEX_QUERY_ROWS, _SCALE_COUNT], target_memory=pl.Mem.LeftScale,
                )
                scale1: pl.Tile[
                    [_REINDEX_QUERY_ROWS, _SCALE_COUNT], pl.FP8E8M0,
                    pl.MemRef("qli_query_scale", slots=3)[1], pl.Mem.LeftScale,
                ] = pl.tile.extract(
                    scale_mat, 1 * _REINDEX_QUERY_ROWS, 0, [_REINDEX_QUERY_ROWS, _SCALE_COUNT], target_memory=pl.Mem.LeftScale,
                )
                scale2: pl.Tile[
                    [_REINDEX_QUERY_ROWS, _SCALE_COUNT], pl.FP8E8M0,
                    pl.MemRef("qli_query_scale", slots=3)[2], pl.Mem.LeftScale,
                ] = pl.tile.extract(
                    scale_mat, 2 * _REINDEX_QUERY_ROWS, 0, [_REINDEX_QUERY_ROWS, _SCALE_COUNT], target_memory=pl.Mem.LeftScale,
                )
                for kv_slot in pl.range(_REINDEX_KV_STAGES):
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, kv_slot)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)

                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4)
                for panel in pl.range(first_panel, last_panel):
                    panel_index = panel - first_panel
                    kv_slot = panel_index % _REINDEX_KV_STAGES
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, kv_slot)
                    payload: pl.Tile[
                        [_REINDEX_PANEL_ROWS, INDEX_DIM // 2], pl.UINT8, pl.MemRef("qli_key_l1", slots=_REINDEX_KV_STAGES)[kv_slot], pl.Mem.Mat,
                    ] = pl.tile.create([_REINDEX_PANEL_ROWS, INDEX_DIM // 2], dtype=pl.UINT8, target_memory=pl.Mem.Mat)
                    scale_bank: pl.Tile[
                        [_REINDEX_PANEL_ROWS, _SCALE_COUNT], pl.FP8E8M0, pl.MemRef("qli_scale_l1"), pl.Mem.Mat,
                        pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
                    ] = pl.tile.create([_REINDEX_PANEL_ROWS, _SCALE_COUNT], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4)
                    p0 = _short_physical_page(table, request, panel * 4, last_page128, cache_pages)
                    p1 = _short_physical_page(table, request, panel * 4 + 1, last_page128, cache_pages)
                    p2 = _short_physical_page(table, request, panel * 4 + 2, last_page128, cache_pages)
                    p3 = _short_physical_page(table, request, panel * 4 + 3, last_page128, cache_pages)
                    if p1 == p0 + 1 and p2 == p0 + 2 and p3 == p0 + 3:
                        pl.tile.gather_row(payload, flat_keys, [0, 0], [p0 * 128, 0], [512, 64])
                        pl.tile.gather_row(scale_bank, flat_scales, [0, 0], [p0 * 128, 0], [512, 4])
                    else:
                        pl.tile.gather_row(payload, flat_keys, [0, 0], [p0 * 128, 0], [128, 64])
                        pl.tile.gather_row(scale_bank, flat_scales, [0, 0], [p0 * 128, 0], [128, 4])
                        pl.tile.gather_row(payload, flat_keys, [128, 0], [p1 * 128, 0], [128, 64])
                        pl.tile.gather_row(scale_bank, flat_scales, [128, 0], [p1 * 128, 0], [128, 4])
                        pl.tile.gather_row(payload, flat_keys, [256, 0], [p2 * 128, 0], [128, 64])
                        pl.tile.gather_row(scale_bank, flat_scales, [256, 0], [p2 * 128, 0], [128, 4])
                        pl.tile.gather_row(payload, flat_keys, [384, 0], [p3 * 128, 0], [128, 64])
                        pl.tile.gather_row(scale_bank, flat_scales, [384, 0], [p3 * 128, 0], [128, 4])
                    key_mat: pl.Tile[
                        [_REINDEX_PANEL_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_key_l1", slots=_REINDEX_KV_STAGES)[kv_slot], pl.Mem.Mat,
                    ] = pl.tile.create([_REINDEX_PANEL_ROWS // 2, INDEX_DIM], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, kv_slot, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, kv_slot, core_type=pl.KernelType.AIC)
                    right = pl.tile.move(pl.tile.transpose_view(key_mat), target_memory=pl.Mem.Right)
                    right_scale = pl.tile.move(pl.tile.transpose_view(scale_bank), target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, kv_slot, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    for q_tile in pl.range(tile_count):
                        acc_slot = (panel_index * tile_count + q_tile) % 2
                        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot, core_type=pl.KernelType.AIC)
                        owner = (q_tile + panel_index % 2 * (tile_count % 2)) % 2
                        slot = ((panel_index * tile_count + q_tile) // 2) % mailbox_slots
                        event = pl.cast(slot * 2, pl.INT32)
                        mailbox: pl.Tile[
                            [_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.BF16,
                            pl.MemRef("idx_dot_channel", slots=mailbox_slots)[slot], pl.Mem.Vec,
                        ] = pl.tile.create([_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], dtype=pl.BF16, target_memory=pl.Mem.Vec)
                        if q_tile == 0:
                            dot: pl.Tile[
                                [_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.FP32,
                                pl.MemRef("score_acc", slots=2)[acc_slot], pl.Mem.Acc,
                            ] = pl.matmul_mx(left0, scale0, right, right_scale)
                            _send_short_dot(dot, mailbox, owner, event, acc_slot)
                        elif q_tile == 1:
                            dot: pl.Tile[
                                [_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.FP32,
                                pl.MemRef("score_acc", slots=2)[acc_slot], pl.Mem.Acc,
                            ] = pl.matmul_mx(left1, scale1, right, right_scale)
                            _send_short_dot(dot, mailbox, owner, event, acc_slot)
                        else:
                            dot: pl.Tile[
                                [_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.FP32,
                                pl.MemRef("score_acc", slots=2)[acc_slot], pl.Mem.Acc,
                            ] = pl.matmul_mx(left2, scale2, right, right_scale)
                            _send_short_dot(dot, mailbox, owner, event, acc_slot)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4)
                for kv_slot in pl.range(_REINDEX_KV_STAGES):
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, kv_slot)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
        run_begin = run_end
        first_split = pl.cast(0, pl.INDEX)

    for slot in pl.range(mailbox_slots):
        done = pl.cast(2 * slot + 1, pl.INT32)
        pl.system.wait_intra_block(done, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
        pl.system.wait_intra_block(
            pl.cast(done + _REINDEX_AIV_LANE_EVENT_STRIDE, pl.INT32),
            pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC,
        )


@pl.jit.incore(level=pl.Level.AIV)
def _score_short_vector(
    weights: pl.Tensor, key_scale: pl.Tensor, table: pl.Tensor, request_ids: pl.Tensor,
    lengths: pl.Tensor, metadata: pl.Tensor, scores: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    # Mirror the first Mat allocation of the Cube kernel.
    lane = pl.tile.get_subblock_idx()
    page_rows = pl.tensor.dim(key_scale, 1)
    cache_pages = pl.tensor.dim(key_scale, 0)
    pl.system.set_intra_block(1, pipe=pl.PipeType.V)
    pl.system.set_intra_block(3, pipe=pl.PipeType.V)
    pl.system.set_intra_block(5, pipe=pl.PipeType.V)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
    worker = pl.tile.get_block_idx()
    run_begin, first_split, end_run, end_split = score_metadata_range(metadata)
    max_visible = pl.tensor.dim(table, 1) * page_rows
    request_count = pl.tensor.dim(table, 0)
    while run_begin < active and run_begin <= end_run:
        request = pl.read(request_ids, [run_begin])
        run_end = run_begin
        visible = pl.cast(0, pl.INDEX)
        shortest = pl.cast(2147483647, pl.INDEX)
        same_request = True
        while run_end < active and same_request:
            same_request = pl.read(request_ids, [run_end]) == request
            if same_request:
                length = pl.min(max_visible, pl.cast(pl.read(lengths, [run_end]), pl.INDEX))
                visible = pl.max(visible, length)
                shortest = pl.min(shortest, length)
                run_end = run_end + 1
        first_panel = first_split * (_REINDEX_METADATA_SPLIT // _REINDEX_PANEL_ROWS)
        last_panel = (visible + _REINDEX_PANEL_ROWS - 1) // _REINDEX_PANEL_ROWS
        if run_begin == end_run:
            last_panel = pl.min(last_panel, end_split * (_REINDEX_METADATA_SPLIT // _REINDEX_PANEL_ROWS))
        if first_panel < last_panel and 0 <= request and request < request_count and cache_pages > 0:
            last_page64 = (visible - 1) // 64
            last_page128 = (visible - 1) // 128
            for q_begin in pl.range(run_begin, run_end, _REINDEX_GROUP_TOKENS):
                q_end = pl.min(run_end, q_begin + _REINDEX_GROUP_TOKENS)
                q_count = q_end - q_begin
                tile_count = (q_count + _REINDEX_QUERY_TOKENS - 1) // _REINDEX_QUERY_TOKENS
                input_weights = pl.tile.load(
                    weights, [q_begin, 0], [_REINDEX_GROUP_TOKENS, INDEX_H],
                    valid_shape=[q_count, INDEX_H], target_memory=pl.Mem.Vec,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                normalized = pl.mul(input_weights, 0.015625)
                weight_values = pl.reshape(pl.set_validshape(normalized, _REINDEX_GROUP_TOKENS, INDEX_H),
                                           [_REINDEX_GROUP_TOKENS * INDEX_H])
                for panel in pl.range(first_panel, last_panel):
                    begin = panel * _REINDEX_PANEL_ROWS
                    panel_index = panel - first_panel
                    for q_tile in pl.range(tile_count):
                        owner = (q_tile + panel_index % 2 * (tile_count % 2)) % 2
                        if lane == owner:
                            pair = (panel_index * tile_count + q_tile) // 2
                            slot = pair % 3
                            event = pl.cast(slot * 2, pl.INT32)
                            dots: pl.Tile[
                                [3 * _REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.BF16,
                                pl.MemRef("idx_dot_channel"), pl.Mem.Vec,
                            ] = pl.tile.create([3 * _REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], dtype=pl.BF16,
                                               target_memory=pl.Mem.Vec)
                            token_in_group = q_tile * _REINDEX_QUERY_TOKENS
                            token = q_begin + token_in_group
                            pl.system.wait_intra_block(event, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
                            pl.tile.mark_remote_written(dots)
                            dot_values = pl.reshape(dots, [3 * _REINDEX_QUERY_ROWS * _REINDEX_PANEL_ROWS])
                            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                            if token + 1 < q_end:
                                result = _reduce_short_panel(
                                    dot_values, weight_values, slot, token_in_group,
                                    True, 3,
                                )
                            else:
                                result = _reduce_short_panel(
                                    dot_values, weight_values, slot, token_in_group,
                                    False, 3,
                                )
                            pl.system.set_intra_block(
                                pl.cast(event + 1, pl.INT32), pipe=pl.PipeType.V,
                                core_type=pl.KernelType.AIV,
                            )
                            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0, core_type=pl.KernelType.AIV)
                            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0, core_type=pl.KernelType.AIV)
                            if token + 1 < q_end and begin + _REINDEX_PANEL_ROWS <= shortest:
                                scores = pl.store(result, [token, begin], scores)
                            else:
                                length0 = pl.min(max_visible, pl.cast(pl.read(lengths, [token]), pl.INDEX))
                                count0 = pl.min(_REINDEX_PANEL_ROWS, length0 - begin)
                                if count0 > 0:
                                    line0 = pl.tile.slice(result, [1, _REINDEX_PANEL_ROWS], [0, 0], valid_shape=[1, count0])
                                    scores = pl.store(line0, [token, begin], scores)
                                if token + 1 < q_end:
                                    length1 = pl.min(max_visible, pl.cast(pl.read(lengths, [token + 1]), pl.INDEX))
                                    count1 = pl.min(_REINDEX_PANEL_ROWS, length1 - begin)
                                    if count1 > 0:
                                        line1 = pl.tile.slice(result, [1, _REINDEX_PANEL_ROWS], [1, 0], valid_shape=[1, count1])
                                        scores = pl.store(line1, [token + 1, begin], scores)
                            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIV)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIV)
        run_begin = run_end
        first_split = pl.cast(0, pl.INDEX)

    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
    return scores


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _score_short_group(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, key: pl.Tensor, key_scale: pl.Tensor,
    table: pl.Tensor, request_ids: pl.Tensor, lengths: pl.Tensor, metadata: pl.Tensor,
    scores: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr,
):
    _score_short_cube(query, query_scale, key, key_scale, table, request_ids, lengths, metadata, active, route, route_mode, 3)
    return _score_short_vector(weights, key_scale, table, request_ids, lengths, metadata, scores, active, route, route_mode)


@pl.jit.inline(auto_scope=False)
def _select_dense_in_mix(scores: pl.Tensor, lengths: pl.Tensor, table: pl.Tensor, ids: pl.Tensor,
                  output: pl.Tensor[[T_DYN, 512], pl.INT32], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, worker: pl.Scalar[pl.INDEX],
):
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    requests = pl.tensor.dim(table, 0)
    page_count = pl.min(128, pl.tensor.dim(table, 1))
    for token in pl.range(worker, active, pl.tile.get_block_num() * 2):
        valid = pl.max(0, pl.min(pl.read(lengths, [token]), pl.tensor.dim(scores, 1)))
        request = pl.read(ids, [token])
        result = pl.tile.full([INDEX_TOPK], dtype=pl.INT32, value=-1)
        if valid > 0 and 0 <= request and request < requests:
            cols = (valid + 511) // 512 * 512
            row = pl.tile.load(scores, [token, 0], [1, _REINDEX_POOL_ROWS], valid_shape=[1, valid], target_memory=pl.Mem.Vec)
            table_info = pl.tile.load(table, [request, 0], [1, 128], valid_shape=[1, page_count], target_memory=pl.Mem.Vec)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            vals = pl.reshape(pl.tile.fillpad_inplace(row, pad_value=pl.PadValue.zero), [_REINDEX_POOL_ROWS])
            pages = pl.reshape(pl.set_validshape(table_info, 1, 128), [128])
            rank = vals
            valid32 = pl.cast(valid, pl.INT32)
            high_hist = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                all_bytes = pl.reg.full_mask(lanes=256)
                initial = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT16)
                for step, (even_hist, odd_hist) in pl.hardware_loop(cols // 512, init_values=(initial, initial)):
                    start = step * 512
                    order0 = pl.reg.interpret_cast(pl.reg.load(rank, start, lanes=128), dtype=pl.UINT8)
                    order1 = pl.reg.interpret_cast(pl.reg.load(rank, start + 128, lanes=128), dtype=pl.UINT8)
                    order2 = pl.reg.interpret_cast(pl.reg.load(rank, start + 256, lanes=128), dtype=pl.UINT8)
                    order3 = pl.reg.interpret_cast(pl.reg.load(rank, start + 384, lanes=128), dtype=pl.UINT8)
                    _, high_even = pl.reg.dintlv(order0, order1, all_bytes)
                    _, high_odd = pl.reg.dintlv(order2, order3, all_bytes)
                    even, odd = pl.yield_(pl.reg.chist(even_hist, high_even, all_bytes),
                                          pl.reg.chist(odd_hist, high_odd, all_bytes))
                _written = pl.reg.store(high_hist, 0, pl.reg.add(even, odd, pl.reg.full_mask(lanes=256)))
            positions = pl.tile.full([INDEX_TOPK], dtype=pl.UINT16, value=65535)
            scratch = pl.tile.create([_REINDEX_POOL_ROWS], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            positions = _select_vector(rank, high_hist, positions, scratch, cols, auto_vf_sync=True)
            pl.system.barrier(pipe=pl.PipeType.V)
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=64)
                missing = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                inner_mask = pl.reg.broadcast(127, lanes=64, dtype=pl.INT32)
                for step in pl.hardware_loop(INDEX_TOPK // 64):
                    raw = pl.reg.load(positions, step * 64, lanes=64)
                    logical = pl.reg.interpret_cast(pl.reg.convert(raw, dtype=pl.UINT32), dtype=pl.INT32)
                    chosen = pl.reg.compares(logical, valid32, mask, predicate="lt")
                    page_index = pl.reg.interpret_cast(pl.reg.shift_rights(logical, 7, mask), dtype=pl.UINT32)
                    page = pl.reg.gather(pages, page_index, chosen)
                    phys = pl.reg.add(pl.reg.shift_lefts(page, 7, mask), pl.reg.bitwise_and(logical, inner_mask, mask), mask)
                    _picked = pl.reg.store(result, step * 64, pl.reg.select(chosen, phys, missing))
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        output = pl.store(pl.reshape(result, [1, INDEX_TOPK]), [token, 0], output)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    return output


@pl.jit.incore(level=pl.Level.AIV)
def _score_dense_vector(
    weights: pl.Tensor, key_scale: pl.Tensor, table: pl.Tensor, request_ids: pl.Tensor,
    lengths: pl.Tensor, metadata: pl.Tensor, scores: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, output: pl.Out[pl.Tensor[[T_DYN, 512], pl.INT32]],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    # Mirror the first Mat allocation of the Cube kernel.
    lane = pl.tile.get_subblock_idx()
    page_rows = pl.tensor.dim(key_scale, 1)
    cache_pages = pl.tensor.dim(key_scale, 0)
    pl.system.set_intra_block(1, pipe=pl.PipeType.V)
    pl.system.set_intra_block(3, pipe=pl.PipeType.V)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
    selector = pl.tile.get_block_idx() * 2 + lane
    worker = pl.min(pl.tile.get_block_idx(), 31)
    score_active = active
    if pl.tile.get_block_idx() >= 32:
        score_active = pl.cast(0, pl.INT32)
    run_begin, first_split, end_run, end_split = score_metadata_range(metadata)
    max_visible = pl.tensor.dim(table, 1) * page_rows
    request_count = pl.tensor.dim(table, 0)
    while run_begin < score_active and run_begin <= end_run:
        request = pl.read(request_ids, [run_begin])
        run_end = run_begin
        visible = pl.cast(0, pl.INDEX)
        shortest = pl.cast(2147483647, pl.INDEX)
        same_request = True
        while run_end < active and same_request:
            same_request = pl.read(request_ids, [run_end]) == request
            if same_request:
                length = pl.min(max_visible, pl.cast(pl.read(lengths, [run_end]), pl.INDEX))
                visible = pl.max(visible, length)
                shortest = pl.min(shortest, length)
                run_end = run_end + 1
        first_panel = first_split * (_REINDEX_METADATA_SPLIT // _REINDEX_PANEL_ROWS)
        last_panel = (visible + _REINDEX_PANEL_ROWS - 1) // _REINDEX_PANEL_ROWS
        if run_begin == end_run:
            last_panel = pl.min(last_panel, end_split * (_REINDEX_METADATA_SPLIT // _REINDEX_PANEL_ROWS))
        if first_panel < last_panel and 0 <= request and request < request_count and cache_pages > 0:
            last_page64 = (visible - 1) // 64
            last_page128 = (visible - 1) // 128
            for q_begin in pl.range(run_begin, run_end, _REINDEX_GROUP_TOKENS):
                q_end = pl.min(run_end, q_begin + _REINDEX_GROUP_TOKENS)
                q_count = q_end - q_begin
                tile_count = (q_count + _REINDEX_QUERY_TOKENS - 1) // _REINDEX_QUERY_TOKENS
                input_weights = pl.tile.load(
                    weights, [q_begin, 0], [_REINDEX_GROUP_TOKENS, INDEX_H],
                    valid_shape=[q_count, INDEX_H], target_memory=pl.Mem.Vec,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                normalized = pl.mul(input_weights, 0.015625)
                weight_values = pl.reshape(pl.set_validshape(normalized, _REINDEX_GROUP_TOKENS, INDEX_H),
                                           [_REINDEX_GROUP_TOKENS * INDEX_H])
                for panel in pl.range(first_panel, last_panel):
                    begin = panel * _REINDEX_PANEL_ROWS
                    panel_index = panel - first_panel
                    for q_tile in pl.range(tile_count):
                        owner = (q_tile + panel_index % 2 * (tile_count % 2)) % 2
                        if lane == owner:
                            pair = (panel_index * tile_count + q_tile) // 2
                            slot = pair % 2
                            event = pl.cast(slot * 2, pl.INT32)
                            dots: pl.Tile[
                                [2 * _REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.BF16,
                                pl.MemRef("idx_dot_channel"), pl.Mem.Vec,
                            ] = pl.tile.create([2 * _REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], dtype=pl.BF16,
                                               target_memory=pl.Mem.Vec)
                            token_in_group = q_tile * _REINDEX_QUERY_TOKENS
                            token = q_begin + token_in_group
                            pl.system.wait_intra_block(event, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
                            pl.tile.mark_remote_written(dots)
                            dot_values = pl.reshape(dots, [2 * _REINDEX_QUERY_ROWS * _REINDEX_PANEL_ROWS])
                            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                            if token + 1 < q_end:
                                result = _reduce_short_panel(
                                    dot_values, weight_values, slot, token_in_group,
                                    True, 2,
                                )
                            else:
                                result = _reduce_short_panel(
                                    dot_values, weight_values, slot, token_in_group,
                                    False, 2,
                                )
                            pl.system.set_intra_block(
                                pl.cast(event + 1, pl.INT32), pipe=pl.PipeType.V,
                                core_type=pl.KernelType.AIV,
                            )
                            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0, core_type=pl.KernelType.AIV)
                            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0, core_type=pl.KernelType.AIV)
                            if token + 1 < q_end and begin + _REINDEX_PANEL_ROWS <= shortest:
                                scores = pl.store(result, [token, begin], scores)
                            else:
                                length0 = pl.min(max_visible, pl.cast(pl.read(lengths, [token]), pl.INDEX))
                                count0 = pl.min(_REINDEX_PANEL_ROWS, length0 - begin)
                                if count0 > 0:
                                    line0 = pl.tile.slice(result, [1, _REINDEX_PANEL_ROWS], [0, 0], valid_shape=[1, count0])
                                    scores = pl.store(line0, [token, begin], scores)
                                if token + 1 < q_end:
                                    length1 = pl.min(max_visible, pl.cast(pl.read(lengths, [token + 1]), pl.INDEX))
                                    count1 = pl.min(_REINDEX_PANEL_ROWS, length1 - begin)
                                    if count1 > 0:
                                        line1 = pl.tile.slice(result, [1, _REINDEX_PANEL_ROWS], [1, 0], valid_shape=[1, count1])
                                        scores = pl.store(line1, [token + 1, begin], scores)
                            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIV)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIV)
        run_begin = run_end
        first_split = pl.cast(0, pl.INDEX)

    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
    # Every selector may consume scores written by other MIX workers.
    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
    pl.system.cacheinvalid()
    pl.system.syncall(core_type=pl.KernelType.AIV)
    pl.system.cacheinvalid()
    return _select_dense_in_mix(scores, lengths, table, request_ids, output, active, route, route_mode,
                                selector)


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _score_dense_group(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, key: pl.Tensor, key_scale: pl.Tensor,
    table: pl.Tensor, request_ids: pl.Tensor, lengths: pl.Tensor, metadata: pl.Tensor,
    scores: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, output: pl.Out[pl.Tensor[[T_DYN, 512], pl.INT32]],
):
    _score_short_cube(query, query_scale, key, key_scale, table, request_ids, lengths, metadata, active, route, route_mode, 2)
    return _score_dense_vector(weights, key_scale, table, request_ids, lengths, metadata, scores, active, route, route_mode, output)


_REINDEX_SHORT_TABLE_PAGES = 128


@pl.jit.inline(auto_scope=False)
def _is_identity(pool: pl.Tile[[CANDIDATE_TOPK_BLOCKS], pl.INT32, pl.Mem.Vec], pages: pl.Tile[[_REINDEX_SHORT_TABLE_PAGES], pl.INT32, pl.Mem.Vec],
                 count: pl.Scalar[pl.INDEX], live_pages: pl.Scalar[pl.INT32], cache_pages: pl.Scalar[pl.INT32]):
    data = pl.tile.create([16], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    count32 = pl.cast(count, pl.INT32)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        empty = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        for step, (prior,) in pl.hardware_loop((count + 63) // 64, init_values=(empty,)):
            idx = pl.reg.index_gen(pl.cast(step * 64, pl.INT32), lanes=64, dtype=pl.INT32)
            mask = pl.reg.compares(idx, count32, full, predicate="lt")
            actual = pl.reg.load(pool, step * 64, lanes=64)
            bits = pl.reg.interpret_cast(pl.reg.bitwise_xor(actual, idx, mask), dtype=pl.UINT32)
            next_error = pl.yield_(pl.reg.bitwise_or(prior, bits, full))
        flag = pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32)
        page_idx = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
        lo_pages = pl.reg.load(pages, 0, lanes=64)
        hi_pages = pl.reg.load(pages, 64, lanes=64)
        lo_mask = pl.reg.compares(page_idx, live_pages, full, predicate="lt")
        hi_mask = pl.reg.compares(pl.reg.adds(page_idx, 64, full), live_pages, full, predicate="lt")
        lo_bad = pl.reg.mask_or(pl.reg.compares(lo_pages, 0, lo_mask, predicate="lt"),
                                pl.reg.compares(lo_pages, cache_pages, lo_mask, predicate="ge"))
        hi_bad = pl.reg.mask_or(pl.reg.compares(hi_pages, 0, hi_mask, predicate="lt"),
                                pl.reg.compares(hi_pages, cache_pages, hi_mask, predicate="ge"))
        page_error = pl.reg.select(pl.reg.mask_or(lo_bad, hi_bad), flag, empty)
        mixed = pl.reg.bitwise_or(next_error, page_error, full)
        _written = pl.reg.store(data, 0, pl.reg.reduce_max(mixed, full))
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 3)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 3)
    return pl.tile.read(data, [0]) == 0


@pl.jit.inline(auto_scope=False)
def _pick_dense(vals: pl.Tile[[_REINDEX_POOL_ROWS], pl.UINT16, pl.Mem.Vec],
                pages: pl.Tile[[_REINDEX_SHORT_TABLE_PAGES], pl.INT32, pl.Mem.Vec],
                result: pl.Tile[[INDEX_TOPK], pl.INT32, pl.Mem.Vec], valid: pl.Scalar[pl.INDEX]):
    cols = (valid + 255) // 256 * 256
    rank = vals
    valid32 = pl.cast(valid, pl.INT32)
    high_hist = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    aligned = valid // 256
    tail = pl.cast(valid % 256, pl.INT32)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        all_bytes = pl.reg.full_mask(lanes=256)
        initial = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT16)
        for step, (running,) in pl.hardware_loop(aligned, init_values=(initial,)):
            start = step * 256
            order0 = pl.reg.load(rank, start, lanes=128)
            order1 = pl.reg.load(rank, start + 128, lanes=128)
            _, high = pl.reg.dintlv(pl.reg.interpret_cast(order0, dtype=pl.UINT8), pl.reg.interpret_cast(order1, dtype=pl.UINT8), all_bytes)
            hist = pl.yield_(pl.reg.chist(running, high, all_bytes))
        _base_histogram = pl.reg.store(high_hist, 0, hist)
    if tail > 0:
        tail_values = vals
        pl.system.barrier(pipe=pl.PipeType.V)
        with pl.reg_scope():
            tail_mask16 = pl.reg.full_mask(lanes=128)
            tail_mask8 = pl.reg.full_mask(lanes=256)
            tail_invalid = pl.reg.broadcast(127, lanes=128, dtype=pl.UINT16)
            base_histogram = pl.reg.load(high_hist, lanes=256)
            start2 = aligned * 256
            idx0 = pl.reg.interpret_cast(pl.reg.index_gen(pl.cast(start2, pl.INT16), lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
            idx1 = pl.reg.adds(idx0, 128, tail_mask16)
            tail0 = pl.reg.gather(tail_values, idx0, tail_mask16)
            tail1 = pl.reg.gather(tail_values, idx1, tail_mask16)
            mask0 = pl.reg.active_mask(pl.min(128,tail), lanes=128)
            mask1 = pl.reg.active_mask(pl.max(0,tail-128), lanes=128)
            rank0 = pl.reg.select(mask0, tail0, tail_invalid)
            rank1 = pl.reg.select(mask1, tail1, tail_invalid)
            _tail0 = pl.reg.scatter(rank, idx0, rank0, tail_mask16)
            _tail1 = pl.reg.scatter(rank, idx1, rank1, tail_mask16)
            _tail_lo, tail_hi = pl.reg.dintlv(pl.reg.interpret_cast(rank0, dtype=pl.UINT8), pl.reg.interpret_cast(rank1, dtype=pl.UINT8), tail_mask8)
            final = pl.reg.chist(base_histogram, tail_hi, tail_mask8)
            _hist = pl.reg.store(high_hist, 0, final)
    positions = pl.tile.full([INDEX_TOPK], dtype=pl.UINT16, value=65535)
    scratch = pl.tile.create([_REINDEX_POOL_ROWS], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    positions = _select_positions_with_squeeze(rank, high_hist, positions, scratch, cols, INDEX_TOPK, 127, _REINDEX_POOL_ROWS)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        missing = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
        inner_mask = pl.reg.broadcast(127, lanes=64, dtype=pl.INT32)
        for step in pl.hardware_loop(INDEX_TOPK // 64):
            raw = pl.reg.load(positions, step * 64, lanes=64)
            logical = pl.reg.interpret_cast(pl.reg.convert(raw, dtype=pl.UINT32), dtype=pl.INT32)
            chosen = pl.reg.compares(logical, valid32, mask, predicate="lt")
            page_index = pl.reg.interpret_cast(pl.reg.shift_rights(logical, 7, mask), dtype=pl.UINT32)
            page = pl.reg.gather(pages, page_index, chosen)
            phys = pl.reg.add(pl.reg.shift_lefts(page, 7, mask), pl.reg.bitwise_and(logical, inner_mask, mask), mask)
            _picked = pl.reg.store(result, step * 64, pl.reg.select(chosen, phys, missing))
    return result


@pl.jit.inline(auto_scope=False)
def _pick_pool(raw_scores: pl.Tile[[_REINDEX_POOL_ROWS], pl.UINT16, pl.Mem.Vec],
               pool: pl.Tile[[CANDIDATE_TOPK_BLOCKS], pl.INT32, pl.Mem.Vec],
               maps: pl.Tile[[_REINDEX_SHORT_TABLE_PAGES], pl.INT32, pl.Mem.Vec],
               result: pl.Tile[[INDEX_TOPK], pl.INT32, pl.Mem.Vec],
               pool_count: pl.Scalar[pl.INDEX], visible: pl.Scalar[pl.INT32],
               cache_pages: pl.Scalar[pl.INT32], table: pl.Tensor,
               request: pl.Scalar[pl.INDEX], page_count: pl.Scalar[pl.INDEX]):
    width = (pool_count * 8 + 255) // 256 * 256
    visible_blocks = pl.cast((visible + 7) // 8, pl.INT32)
    size=pl.cast(pool_count*8,pl.INT32)
    rank=pl.tile.create([_REINDEX_POOL_ROWS],dtype=pl.UINT16,target_memory=pl.Mem.Vec)
    high_hist=pl.tile.create([256],dtype=pl.UINT16,target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full=pl.reg.full_mask(lanes=128)
        bytes_mask=pl.reg.full_mask(lanes=256)
        half=pl.reg.active_mask(128,lanes=256)
        invalid=pl.reg.broadcast(127,lanes=128,dtype=pl.UINT16)
        wide=pl.reg.full_mask(lanes=64)
        halfwords=pl.reg.full_mask(lanes=128)
        missing=pl.reg.broadcast(65535,lanes=64,dtype=pl.INT32)
        row_mask=pl.reg.broadcast(7,lanes=64,dtype=pl.INT32)
        initial=pl.reg.broadcast(0,lanes=256,dtype=pl.UINT16)
        for step,(running,) in pl.hardware_loop(width//128,init_values=(initial,)):
            offset=step*128
            pos0=pl.reg.index_gen(pl.cast(offset,pl.INT32),lanes=64,dtype=pl.INT32)
            pos1=pl.reg.adds(pos0,64,wide)
            valid0=pl.reg.compares(pos0,size,wide,predicate='lt')
            idx0=pl.reg.interpret_cast(pl.reg.shift_rights(pos0,3,wide),dtype=pl.UINT32)
            block0=pl.reg.gather(pool,idx0,valid0)
            inner0=pl.reg.bitwise_and(pos0,row_mask,wide)
            logical0=pl.reg.add(pl.reg.shift_lefts(block0,3,wide),inner0,wide)
            valid0=pl.reg.compares(block0,0,valid0,predicate='ge')
            valid0=pl.reg.compares(block0,visible_blocks,valid0,predicate='lt')
            valid0=pl.reg.compares(logical0,visible,valid0,predicate='lt')
            page_idx0=pl.reg.interpret_cast(pl.reg.shift_rights(logical0,7,wide),dtype=pl.UINT32)
            page_id0=pl.reg.gather(maps,page_idx0,valid0)
            valid0=pl.reg.compares(page_id0,0,valid0,predicate='ge')
            valid0=pl.reg.compares(page_id0,cache_pages,valid0,predicate='lt')
            row0=logical0
            packed0=pl.reg.select(valid0,row0,missing)
            valid1=pl.reg.compares(pos1,size,wide,predicate='lt')
            idx1=pl.reg.interpret_cast(pl.reg.shift_rights(pos1,3,wide),dtype=pl.UINT32)
            block1=pl.reg.gather(pool,idx1,valid1)
            inner1=pl.reg.bitwise_and(pos1,row_mask,wide)
            logical1=pl.reg.add(pl.reg.shift_lefts(block1,3,wide),inner1,wide)
            valid1=pl.reg.compares(block1,0,valid1,predicate='ge')
            valid1=pl.reg.compares(block1,visible_blocks,valid1,predicate='lt')
            valid1=pl.reg.compares(logical1,visible,valid1,predicate='lt')
            page_idx1=pl.reg.interpret_cast(pl.reg.shift_rights(logical1,7,wide),dtype=pl.UINT32)
            page_id1=pl.reg.gather(maps,page_idx1,valid1)
            valid1=pl.reg.compares(page_id1,0,valid1,predicate='ge')
            valid1=pl.reg.compares(page_id1,cache_pages,valid1,predicate='lt')
            row1=logical1
            packed1=pl.reg.select(valid1,row1,missing)
            raw0=pl.reg.interpret_cast(packed0,dtype=pl.UINT16)
            raw1=pl.reg.interpret_cast(packed1,dtype=pl.UINT16)
            score_index,_ = pl.reg.dintlv(raw0,raw1,halfwords)
            valid=pl.reg.compares(score_index,65535,full,predicate='ne')
            value=pl.reg.gather(raw_scores,score_index,valid)
            order=pl.reg.select(valid,value,invalid)
            _written=pl.reg.store(rank,offset,order)
            bytes_=pl.reg.interpret_cast(order,dtype=pl.UINT8)
            _low,high=pl.reg.dintlv(bytes_,bytes_,bytes_mask)
            histogram=pl.yield_(pl.reg.chist(running,high,half))
        _hist=pl.reg.store(high_hist,0,histogram)
    positions=pl.tile.full([INDEX_TOPK],dtype=pl.UINT16,value=65535)
    scratch=pl.tile.create([_REINDEX_POOL_ROWS],dtype=pl.UINT16,target_memory=pl.Mem.Vec)
    positions=_select_positions_with_squeeze(rank,high_hist,positions,scratch,width,INDEX_TOPK,127,_REINDEX_POOL_ROWS)
    # Keep the final mapping load outside the register scratch lifetime.
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 5)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 5)
    mapping_tile = pl.tile.load(table, [request, 0], [1, _REINDEX_SHORT_TABLE_PAGES],
                                valid_shape=[1, page_count], target_memory=pl.Mem.Vec)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
    mapping = pl.reshape(pl.set_validshape(mapping_tile, 1, _REINDEX_SHORT_TABLE_PAGES), [_REINDEX_SHORT_TABLE_PAGES])
    with pl.reg_scope():
        mask=pl.reg.full_mask(lanes=64)
        absent=pl.reg.broadcast(-1,lanes=64,dtype=pl.INT32)
        in_block=pl.reg.broadcast(7,lanes=64,dtype=pl.INT32)
        in_page=pl.reg.broadcast(127,lanes=64,dtype=pl.INT32)
        for segment in pl.hardware_loop(INDEX_TOPK//64):
            uncast=pl.reg.load(positions,segment*64,lanes=64)
            position=pl.reg.interpret_cast(pl.reg.convert(uncast,dtype=pl.UINT32),dtype=pl.INT32)
            active_pick=pl.reg.compares(position,size,mask,predicate='lt')
            idx=pl.reg.interpret_cast(pl.reg.shift_rights(position,3,mask),dtype=pl.UINT32)
            chosen_block=pl.reg.gather(pool,idx,active_pick)
            ordered=pl.reg.add(pl.reg.shift_lefts(chosen_block,3,mask),pl.reg.bitwise_and(position,in_block,mask),mask)
            page_idx=pl.reg.interpret_cast(pl.reg.shift_rights(ordered,7,mask),dtype=pl.UINT32)
            page_id=pl.reg.gather(mapping,page_idx,active_pick)
            physical=pl.reg.add(pl.reg.shift_lefts(page_id,7,mask),pl.reg.bitwise_and(ordered,in_page,mask),mask)
            _selected=pl.reg.store(result,segment*64,pl.reg.select(active_pick,physical,absent))
    return result


_KIND_ROWS = pl.dynamic("kind_rows")


@pl.jit.incore(level=pl.Level.AIV)
def _detect_reindex_short_rows(
    lengths: pl.Tensor, table: pl.Tensor, ids: pl.Tensor, pool_ids: pl.Tensor, pool_counts: pl.Tensor,
    kinds: pl.Out[pl.Tensor[[_KIND_ROWS, 16], pl.INT32]], active: pl.Scalar[pl.INT32], cache_pages: pl.Scalar[pl.INT32],
):
    worker = pl.tile.get_block_idx()
    page_count = pl.tensor.dim(table, 1)
    capacity = pl.tensor.dim(pool_ids, 1)
    requests = pl.tensor.dim(table, 0)
    for token in pl.range(worker, active, 64):
        visible = pl.min(pl.max(0, pl.read(lengths, [token])), page_count * 128)
        count = pl.read(pool_counts, [token])
        request = pl.read(ids, [token])
        identity = False
        if visible > 0 and count == (visible + 7) // 8 and count <= capacity and 0 <= request and request < requests:
            page_table = pl.tile.load(table, [request, 0], [1, _REINDEX_SHORT_TABLE_PAGES], valid_shape=[1, page_count], target_memory=pl.Mem.Vec)
            candidates = pl.tile.load(pool_ids, [token, 0], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, count], target_memory=pl.Mem.Vec)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pages = pl.reshape(pl.tile.fillpad(page_table, pad_value=pl.PadValue.zero), [_REINDEX_SHORT_TABLE_PAGES])
            pool = pl.reshape(pl.tile.fillpad(candidates, pad_value=pl.PadValue.zero), [CANDIDATE_TOPK_BLOCKS])
            identity = _is_identity(pool, pages, count, pl.cast((visible + 127) // 128, pl.INT32), cache_pages)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        pl.write(kinds, [token, 0], pl.cast(identity, pl.INT32))
    return kinds


@pl.jit.inline(auto_scope=False)
def plan_short_history(
    keys: pl.Tensor, table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor,
    pool_ids: pl.Tensor, counts: pl.Tensor, active: pl.Scalar[pl.INT32], kinds: pl.Tensor[[_KIND_ROWS, 16], pl.INT32],
):
    cache_pages = pl.cast(pl.tensor.dim(keys, 0), pl.INT32)
    with pl.spmd(64, name_hint="detect_reindex_short_rows"):
        planned = _detect_reindex_short_rows(lengths, table, ids, pool_ids, counts, kinds, active, cache_pages)
    return planned


@pl.jit.incore(level=pl.Level.AIV)
def _select_short_history(
    scores: pl.Tensor, lengths: pl.Tensor, table: pl.Tensor, ids: pl.Tensor,
    pool_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32], pool_counts: pl.Tensor,
    output: pl.Out[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]], active: pl.Scalar[pl.INT32],
    cache_pages: pl.Scalar[pl.INT32], kinds: pl.Tensor[[_KIND_ROWS, 16], pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr,
):
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    worker = pl.tile.get_block_idx()
    page_count = pl.tensor.dim(table, 1)
    pool_capacity = pl.tensor.dim(pool_ids, 1)
    requests = pl.tensor.dim(table, 0)
    for token in pl.range(worker, active, 64):
        visible = pl.min(pl.max(0, pl.read(lengths, [token])), page_count * 128)
        count = pl.min(pl.max(0, pl.read(pool_counts, [token])), pool_capacity)
        request = pl.read(ids, [token])
        result = pl.tile.full([INDEX_TOPK], dtype=pl.INT32, value=-1)
        if visible > 0 and count > 0 and 0 <= request and request < requests:
            ranks = pl.tile.load(scores, [token, 0], [1, _REINDEX_POOL_ROWS], valid_shape=[1, visible], target_memory=pl.Mem.Vec)
            page_table = pl.tile.load(table, [request, 0], [1, _REINDEX_SHORT_TABLE_PAGES], valid_shape=[1, page_count], target_memory=pl.Mem.Vec)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            vals = pl.reshape(pl.tile.fillpad(ranks, pad_value=pl.PadValue.zero), [_REINDEX_POOL_ROWS])
            pages = pl.reshape(pl.tile.fillpad(page_table, pad_value=pl.PadValue.zero), [_REINDEX_SHORT_TABLE_PAGES])
            if pl.read(kinds, [token, 0]) != 0:
                result = _pick_dense(vals, pages, result, visible)
            else:
                candidates = pl.tile.load(pool_ids, [token, 0], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, count], target_memory=pl.Mem.Vec)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
                pool = pl.reshape(pl.tile.fillpad(candidates, pad_value=pl.PadValue.zero), [CANDIDATE_TOPK_BLOCKS])
                pl.system.barrier(pipe=pl.PipeType.V)
                result = _pick_pool(vals, pool, pages, result, count, pl.cast(visible, pl.INT32), cache_pages,
                                    table, pl.cast(request, pl.INDEX), page_count)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        output = pl.store(pl.reshape(result, [1, INDEX_TOPK]), [token, 0], output)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    return output


# Prefix Reindex


_SCALE_EVENT = 8
_SCALE_WORDS = _REINDEX_PANEL_ROWS * _SCALE_COUNT // 2


@pl.jit.inline(auto_scope=False)
def _prefix_physical_page(
    table: pl.Tensor,
    request: pl.Scalar[pl.INT32],
    page: pl.Scalar[pl.INDEX],
    last_page: pl.Scalar[pl.INDEX],
):
    return pl.cast(pl.read(table, [request, pl.min(page, last_page)]), pl.INDEX)


@pl.jit.inline(auto_scope=False)
def _gather_key_pages(
    payload: pl.Tile[[_REINDEX_PANEL_ROWS, INDEX_DIM // 2], pl.UINT8, pl.Mem.Mat],
    key: pl.Tensor,
    table: pl.Tensor,
    request: pl.Scalar[pl.INT32],
    panel: pl.Scalar[pl.INDEX],
    last_page: pl.Scalar[pl.INDEX],
    page_rows: pl.constexpr,
):
    for index in pl.range(_REINDEX_PANEL_ROWS // page_rows):
        logical = panel * (_REINDEX_PANEL_ROWS // page_rows) + index
        physical = _prefix_physical_page(table, request, logical, last_page)
        pl.tile.gather_row(payload, key, [index * page_rows, 0], [physical * page_rows, 0], [page_rows, INDEX_DIM // 2])


@pl.jit.inline(auto_scope=False)
def _load_scale_pages(
    raw: pl.Tile[[1, _REINDEX_PANEL_ROWS * _SCALE_COUNT], pl.FP8E8M0, pl.Mem.Vec],
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request: pl.Scalar[pl.INT32],
    panel: pl.Scalar[pl.INDEX],
    last_page: pl.Scalar[pl.INDEX],
    page_rows: pl.constexpr,
):
    pages = pl.tensor.dim(key_scale, 0) // page_rows
    flat = pl.tensor.view(key_scale, [pages, page_rows * _SCALE_COUNT])
    gathered = pl.reshape(raw, [_REINDEX_PANEL_ROWS // page_rows, page_rows * _SCALE_COUNT])
    for index in pl.range(_REINDEX_PANEL_ROWS // page_rows):
        logical = panel * (_REINDEX_PANEL_ROWS // page_rows) + index
        physical = _prefix_physical_page(table, request, logical, last_page)
        pl.tile.gather_row(gathered, flat, [index, 0], [physical, 0], [1, page_rows * _SCALE_COUNT])


@pl.jit.inline(auto_scope=False)
def _pack_key_scales(raw: pl.Tile[[1, _REINDEX_PANEL_ROWS * _SCALE_COUNT], pl.FP8E8M0, pl.Mem.Vec]):
    bytes = pl.tile.reinterpret_view(raw, pl.UINT8)
    words = pl.tile.reinterpret_view(bytes, pl.UINT16, shape=[_SCALE_WORDS])
    with pl.reg_scope():
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.INT16)
        full = pl.reg.full_mask(lanes=128)
        low = pl.reg.bitwise_and(lane, pl.reg.broadcast(15, lanes=128, dtype=pl.INT16), full)
        low = pl.reg.shift_lefts(low, 1, full)
        pair = pl.reg.bitwise_and(lane, pl.reg.broadcast(16, lanes=128, dtype=pl.INT16), full)
        pair = pl.reg.shift_rights(pair, 4, full)
        high = pl.reg.bitwise_and(lane, pl.reg.broadcast(-32, lanes=128, dtype=pl.INT16), full)
        indices = pl.reg.interpret_cast(pl.reg.add(pl.reg.add(low, pair, full), high, full), dtype=pl.UINT16)
        for block in pl.unroll(_SCALE_WORDS // 128):
            value = pl.reg.load(words, block * 128, lanes=128)
            _written = pl.reg.store(words, block * 128, pl.reg.gather_lanes(value, indices))
    return pl.tile.reinterpret_view(words, pl.BF16, shape=[1, _SCALE_WORDS])


@pl.jit.inline(auto_scope=False)
def _reduce_prefix_panel(
    dots: pl.Tile[[3 * _REINDEX_QUERY_ROWS * _REINDEX_PANEL_ROWS], pl.BF16, pl.Mem.Vec],
    weights: pl.Tile[[_REINDEX_GROUP_TOKENS * INDEX_H], pl.BF16, pl.Mem.Vec],
    slot: pl.Scalar[pl.INDEX],
    token: pl.Scalar[pl.INDEX],
    paired: pl.constexpr,
):
    result: pl.Tile[[2, _REINDEX_PANEL_ROWS], pl.BF16, pl.MemRef("idx_score_out"), pl.Mem.Vec] = pl.tile.create(
        [2, _REINDEX_PANEL_ROWS], dtype=pl.BF16, target_memory=pl.Mem.Vec,
    )
    rows = pl.reshape(result, [2 * _REINDEX_PANEL_ROWS])
    with pl.reg_scope():
        zero = pl.reg.broadcast(0.0, lanes=128, dtype=pl.BF16)
        if paired:
            for head, (sum0, sum1, sum2, sum3, sum4, sum5, sum6, sum7) in pl.hardware_loop(
                INDEX_H, init_values=(zero, zero, zero, zero, zero, zero, zero, zero),
            ):
                offset = (slot * _REINDEX_QUERY_ROWS + head) * _REINDEX_PANEL_ROWS
                next_offset = offset + INDEX_H * _REINDEX_PANEL_ROWS
                scalar0 = pl.reg.load(weights, token * INDEX_H + head, lanes=1)
                scalar1 = pl.reg.load(weights, (token + 1) * INDEX_H + head, lanes=1)
                weight0 = pl.reg.broadcast(scalar0, lanes=128, dtype=pl.BF16)
                weight1 = pl.reg.broadcast(scalar1, lanes=128, dtype=pl.BF16)
                dot0 = pl.reg.load(dots, offset + 0, lanes=128)
                dot1 = pl.reg.load(dots, offset + 128, lanes=128)
                dot2 = pl.reg.load(dots, offset + 256, lanes=128)
                dot3 = pl.reg.load(dots, offset + 384, lanes=128)
                dot4 = pl.reg.load(dots, next_offset + 0, lanes=128)
                dot5 = pl.reg.load(dots, next_offset + 128, lanes=128)
                dot6 = pl.reg.load(dots, next_offset + 256, lanes=128)
                dot7 = pl.reg.load(dots, next_offset + 384, lanes=128)
                out0, out1, out2, out3, out4, out5, out6, out7 = pl.yield_(
                    pl.reg.mula(sum0, pl.reg.maximum(dot0, zero), weight0),
                    pl.reg.mula(sum1, pl.reg.maximum(dot1, zero), weight0),
                    pl.reg.mula(sum2, pl.reg.maximum(dot2, zero), weight0),
                    pl.reg.mula(sum3, pl.reg.maximum(dot3, zero), weight0),
                    pl.reg.mula(sum4, pl.reg.maximum(dot4, zero), weight1),
                    pl.reg.mula(sum5, pl.reg.maximum(dot5, zero), weight1),
                    pl.reg.mula(sum6, pl.reg.maximum(dot6, zero), weight1),
                    pl.reg.mula(sum7, pl.reg.maximum(dot7, zero), weight1),
                )
            rows = pl.reg.store(rows, 0, out0)
            rows = pl.reg.store(rows, 128, out1)
            rows = pl.reg.store(rows, 256, out2)
            rows = pl.reg.store(rows, 384, out3)
            rows = pl.reg.store(rows, 512, out4)
            rows = pl.reg.store(rows, 640, out5)
            rows = pl.reg.store(rows, 768, out6)
            rows = pl.reg.store(rows, 896, out7)
        else:
            for head, (sum0, sum1, sum2, sum3) in pl.hardware_loop(
                INDEX_H, init_values=(zero, zero, zero, zero),
            ):
                offset = (slot * _REINDEX_QUERY_ROWS + head) * _REINDEX_PANEL_ROWS
                scalar = pl.reg.load(weights, token * INDEX_H + head, lanes=1)
                weight = pl.reg.broadcast(scalar, lanes=128, dtype=pl.BF16)
                dot0 = pl.reg.load(dots, offset + 0, lanes=128)
                dot1 = pl.reg.load(dots, offset + 128, lanes=128)
                dot2 = pl.reg.load(dots, offset + 256, lanes=128)
                dot3 = pl.reg.load(dots, offset + 384, lanes=128)
                out0, out1, out2, out3 = pl.yield_(
                    pl.reg.mula(sum0, pl.reg.maximum(dot0, zero), weight),
                    pl.reg.mula(sum1, pl.reg.maximum(dot1, zero), weight),
                    pl.reg.mula(sum2, pl.reg.maximum(dot2, zero), weight),
                    pl.reg.mula(sum3, pl.reg.maximum(dot3, zero), weight),
                )
            rows = pl.reg.store(rows, 0, out0)
            rows = pl.reg.store(rows, 128, out1)
            rows = pl.reg.store(rows, 256, out2)
            rows = pl.reg.store(rows, 384, out3)
    return pl.reshape(rows, [2, _REINDEX_PANEL_ROWS])


@pl.jit.inline(auto_scope=False)
def _send_prefix_dot(
    dot: pl.Tile[[_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.FP32, pl.Mem.Acc],
    mailbox: pl.Tile[[_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.BF16, pl.Mem.Vec],
    owner: pl.Scalar[pl.INDEX],
    event: pl.Scalar[pl.INT32],
    acc_slot: pl.Scalar[pl.INDEX],
):
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, acc_slot, core_type=pl.KernelType.AIC)
    if owner == 0:
        pl.system.wait_intra_block(
            pl.cast(event + 1, pl.INT32), pipe=pl.PipeType.FIX,
            core_type=pl.KernelType.AIC,
        )
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, acc_slot, core_type=pl.KernelType.AIC)
        pl.tpush_to_aiv(dot, split=0, dst=mailbox, aiv_subblockid=0)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot, core_type=pl.KernelType.AIC)
        pl.system.set_intra_block(
            event, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC,
        )
    else:
        pl.system.wait_intra_block(
            pl.cast(event + _REINDEX_AIV_LANE_EVENT_STRIDE + 1, pl.INT32), pipe=pl.PipeType.FIX,
            core_type=pl.KernelType.AIC,
        )
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, acc_slot, core_type=pl.KernelType.AIC)
        pl.tpush_to_aiv(dot, split=0, dst=mailbox, aiv_subblockid=1)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot, core_type=pl.KernelType.AIC)
        pl.system.set_intra_block(
            pl.cast(event + _REINDEX_AIV_LANE_EVENT_STRIDE, pl.INT32), pipe=pl.PipeType.FIX,
            core_type=pl.KernelType.AIC,
        )


@pl.jit.inline(auto_scope=False)
def _score_prefix_cube_body(
    query: pl.Tensor, query_scale: pl.Tensor, key: pl.Tensor, table: pl.Tensor, request_ids: pl.Tensor,
    lengths: pl.Tensor, metadata: pl.Tensor, active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, page_rows: pl.Scalar[pl.INDEX],
):
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    # The producer and consumer declare their scale stages first in Mat.
    scale_bank: pl.Tile[
        [_SCALE_COUNT, _REINDEX_PANEL_ROWS * _REINDEX_KV_STAGES], pl.FP8E8M0, pl.MemRef("idx_scale_l1"), pl.Mem.Mat,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
    ] = pl.tile.create([_SCALE_COUNT, _REINDEX_PANEL_ROWS * _REINDEX_KV_STAGES], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
    query_rows = pl.tensor.dim(query, 0) * INDEX_H
    packed_query = pl.tensor.view(query, [query_rows, INDEX_DIM // 2])
    query_scales = pl.tensor.view(query_scale, [query_rows, _SCALE_COUNT], layout=pl.MX_A_ND)
    worker = pl.tile.get_block_idx()
    run_begin, first_split, end_run, end_split = score_metadata_range(metadata)
    while run_begin < active and run_begin <= end_run:
        request = pl.read(request_ids, [run_begin])
        run_end = run_begin
        visible = pl.cast(0, pl.INDEX)
        same_request = True
        while run_end < active and same_request:
            same_request = pl.read(request_ids, [run_end]) == request
            if same_request:
                visible = pl.max(visible, pl.cast(pl.read(lengths, [run_end]), pl.INDEX))
                run_end = run_end + 1
        first_panel = first_split * (_REINDEX_METADATA_SPLIT // _REINDEX_PANEL_ROWS)
        last_panel = (visible + _REINDEX_PANEL_ROWS - 1) // _REINDEX_PANEL_ROWS
        if run_begin == end_run:
            last_panel = pl.min(last_panel, end_split * (_REINDEX_METADATA_SPLIT // _REINDEX_PANEL_ROWS))
        if first_panel < last_panel:
            last_page64 = (visible - 1) // 64
            last_page128 = (visible - 1) // 128
            for q_begin in pl.range(run_begin, run_end, _REINDEX_GROUP_TOKENS):
                q_end = pl.min(run_end, q_begin + _REINDEX_GROUP_TOKENS)
                q_count = q_end - q_begin
                tile_count = (q_count + _REINDEX_QUERY_TOKENS - 1) // _REINDEX_QUERY_TOKENS

                query_start0 = q_begin
                query_start1 = pl.min(q_begin + _REINDEX_QUERY_TOKENS, q_end - 1)
                query_start2 = pl.min(q_begin + 2 * _REINDEX_QUERY_TOKENS, q_end - 1)
                token_count0 = pl.max(0, pl.min(_REINDEX_QUERY_TOKENS, q_count - 0 * _REINDEX_QUERY_TOKENS))
                query_bytes0: pl.Tile[
                    [_REINDEX_QUERY_ROWS, INDEX_DIM // 2], pl.UINT8, pl.MemRef("qli_query_bytes_0"), pl.Mem.Mat,
                ] = pl.tile.load(
                    packed_query, [query_start0 * INDEX_H, 0], [_REINDEX_QUERY_ROWS, INDEX_DIM // 2],
                    valid_shape=[token_count0 * INDEX_H, INDEX_DIM // 2], target_memory=pl.Mem.Mat,
                )
                token_count1 = pl.max(0, pl.min(_REINDEX_QUERY_TOKENS, q_count - 1 * _REINDEX_QUERY_TOKENS))
                query_bytes1: pl.Tile[
                    [_REINDEX_QUERY_ROWS, INDEX_DIM // 2], pl.UINT8, pl.MemRef("qli_query_bytes_1"), pl.Mem.Mat,
                ] = pl.tile.load(
                    packed_query, [query_start1 * INDEX_H, 0], [_REINDEX_QUERY_ROWS, INDEX_DIM // 2],
                    valid_shape=[token_count1 * INDEX_H, INDEX_DIM // 2], target_memory=pl.Mem.Mat,
                )
                token_count2 = pl.max(0, pl.min(_REINDEX_QUERY_TOKENS, q_count - 2 * _REINDEX_QUERY_TOKENS))
                query_bytes2: pl.Tile[
                    [_REINDEX_QUERY_ROWS, INDEX_DIM // 2], pl.UINT8, pl.MemRef("qli_query_bytes_2"), pl.Mem.Mat,
                ] = pl.tile.load(
                    packed_query, [query_start2 * INDEX_H, 0], [_REINDEX_QUERY_ROWS, INDEX_DIM // 2],
                    valid_shape=[token_count2 * INDEX_H, INDEX_DIM // 2], target_memory=pl.Mem.Mat,
                )
                scale_mat = pl.tile.load(
                    query_scales, [q_begin * INDEX_H, 0], [_REINDEX_QUERY_TILES * _REINDEX_QUERY_ROWS, _SCALE_COUNT],
                    valid_shape=[q_count * INDEX_H, _SCALE_COUNT], target_memory=pl.Mem.Mat,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                query_mat0: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_bytes_0"), pl.Mem.Mat,
                ] = pl.tile.create([_REINDEX_QUERY_ROWS // 2, INDEX_DIM], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat)
                # Keep the live query scale bindings on distinct L0A allocations.
                left0: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_left_0"), pl.Mem.Left,
                ] = pl.tile.move(
                    pl.set_validshape(query_mat0, _REINDEX_QUERY_ROWS // 2, INDEX_DIM), target_memory=pl.Mem.Left,
                )
                query_mat1: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_bytes_1"), pl.Mem.Mat,
                ] = pl.tile.create([_REINDEX_QUERY_ROWS // 2, INDEX_DIM], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat)
                left1: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_left_1"), pl.Mem.Left,
                ] = pl.tile.move(
                    pl.set_validshape(query_mat1, _REINDEX_QUERY_ROWS // 2, INDEX_DIM), target_memory=pl.Mem.Left,
                )
                query_mat2: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_bytes_2"), pl.Mem.Mat,
                ] = pl.tile.create([_REINDEX_QUERY_ROWS // 2, INDEX_DIM], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat)
                left2: pl.Tile[
                    [_REINDEX_QUERY_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_query_left_2"), pl.Mem.Left,
                ] = pl.tile.move(
                    pl.set_validshape(query_mat2, _REINDEX_QUERY_ROWS // 2, INDEX_DIM), target_memory=pl.Mem.Left,
                )
                scale_mat = pl.set_validshape(scale_mat, _REINDEX_QUERY_TILES * _REINDEX_QUERY_ROWS, _SCALE_COUNT)
                scale0: pl.Tile[
                    [_REINDEX_QUERY_ROWS, _SCALE_COUNT], pl.FP8E8M0,
                    pl.MemRef("qli_query_scale", slots=3)[0], pl.Mem.LeftScale,
                ] = pl.tile.extract(
                    scale_mat, 0 * _REINDEX_QUERY_ROWS, 0, [_REINDEX_QUERY_ROWS, _SCALE_COUNT], target_memory=pl.Mem.LeftScale,
                )
                scale1: pl.Tile[
                    [_REINDEX_QUERY_ROWS, _SCALE_COUNT], pl.FP8E8M0,
                    pl.MemRef("qli_query_scale", slots=3)[1], pl.Mem.LeftScale,
                ] = pl.tile.extract(
                    scale_mat, 1 * _REINDEX_QUERY_ROWS, 0, [_REINDEX_QUERY_ROWS, _SCALE_COUNT], target_memory=pl.Mem.LeftScale,
                )
                scale2: pl.Tile[
                    [_REINDEX_QUERY_ROWS, _SCALE_COUNT], pl.FP8E8M0,
                    pl.MemRef("qli_query_scale", slots=3)[2], pl.Mem.LeftScale,
                ] = pl.tile.extract(
                    scale_mat, 2 * _REINDEX_QUERY_ROWS, 0, [_REINDEX_QUERY_ROWS, _SCALE_COUNT], target_memory=pl.Mem.LeftScale,
                )
                for kv_slot in pl.range(_REINDEX_KV_STAGES):
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, kv_slot)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)

                for panel in pl.range(first_panel, last_panel):
                    panel_index = panel - first_panel
                    kv_slot = panel_index % _REINDEX_KV_STAGES
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, kv_slot)
                    scale_event = pl.cast(_SCALE_EVENT + kv_slot + (kv_slot % 2) * _REINDEX_AIV_LANE_EVENT_STRIDE, pl.INT32)
                    payload: pl.Tile[
                        [_REINDEX_PANEL_ROWS, INDEX_DIM // 2], pl.UINT8, pl.MemRef("qli_key_l1", slots=_REINDEX_KV_STAGES)[kv_slot], pl.Mem.Mat,
                    ] = pl.tile.create([_REINDEX_PANEL_ROWS, INDEX_DIM // 2], dtype=pl.UINT8, target_memory=pl.Mem.Mat)
                    if page_rows == 128:
                        _gather_key_pages(payload, key, table, request, panel, last_page128, 128)
                    else:
                        _gather_key_pages(payload, key, table, request, panel, last_page64, 64)
                    key_mat: pl.Tile[
                        [_REINDEX_PANEL_ROWS // 2, INDEX_DIM], pl.FP4E2M1X2, pl.MemRef("qli_key_l1", slots=_REINDEX_KV_STAGES)[kv_slot], pl.Mem.Mat,
                    ] = pl.tile.create([_REINDEX_PANEL_ROWS // 2, INDEX_DIM], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, kv_slot, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, kv_slot, core_type=pl.KernelType.AIC)
                    right = pl.tile.move(pl.tile.transpose_view(key_mat), target_memory=pl.Mem.Right)
                    pl.system.wait_intra_block(scale_event, pipe=pl.PipeType.MTE1)
                    right_scale = pl.tile.extract(
                        scale_bank, 0, kv_slot * _REINDEX_PANEL_ROWS, [_SCALE_COUNT, _REINDEX_PANEL_ROWS],
                        target_memory=pl.Mem.RightScale,
                    )
                    pl.system.set_intra_block(scale_event, pipe=pl.PipeType.MTE1)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, kv_slot, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    for q_tile in pl.range(tile_count):
                        acc_slot = (panel_index * tile_count + q_tile) % 2
                        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot, core_type=pl.KernelType.AIC)
                        owner = (q_tile + panel_index % 2 * (tile_count % 2)) % 2
                        slot = ((panel_index * tile_count + q_tile) // 2) % 3
                        event = pl.cast(slot * 2, pl.INT32)
                        mailbox: pl.Tile[
                            [_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.BF16,
                            pl.MemRef("idx_dot_channel", slots=3)[slot], pl.Mem.Vec,
                        ] = pl.tile.create([_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], dtype=pl.BF16, target_memory=pl.Mem.Vec)
                        if q_tile == 0:
                            dot: pl.Tile[
                                [_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.FP32,
                                pl.MemRef("score_acc", slots=2)[acc_slot], pl.Mem.Acc,
                            ] = pl.matmul_mx(left0, scale0, right, right_scale)
                            _send_prefix_dot(dot, mailbox, owner, event, acc_slot)
                        elif q_tile == 1:
                            dot: pl.Tile[
                                [_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.FP32,
                                pl.MemRef("score_acc", slots=2)[acc_slot], pl.Mem.Acc,
                            ] = pl.matmul_mx(left1, scale1, right, right_scale)
                            _send_prefix_dot(dot, mailbox, owner, event, acc_slot)
                        else:
                            dot: pl.Tile[
                                [_REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.FP32,
                                pl.MemRef("score_acc", slots=2)[acc_slot], pl.Mem.Acc,
                            ] = pl.matmul_mx(left2, scale2, right, right_scale)
                            _send_prefix_dot(dot, mailbox, owner, event, acc_slot)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                for kv_slot in pl.range(_REINDEX_KV_STAGES):
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, kv_slot)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
        run_begin = run_end
        first_split = pl.cast(0, pl.INDEX)

    for slot in pl.range(3):
        done = pl.cast(2 * slot + 1, pl.INT32)
        pl.system.wait_intra_block(done, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
        pl.system.wait_intra_block(
            pl.cast(done + _REINDEX_AIV_LANE_EVENT_STRIDE, pl.INT32),
            pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC,
        )


@pl.jit.incore(level=pl.Level.AIC)
def _score_prefix_cube(
    query: pl.Tensor, query_scale: pl.Tensor, key: pl.Tensor, table: pl.Tensor, request_ids: pl.Tensor,
    lengths: pl.Tensor, metadata: pl.Tensor, active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, page_rows: pl.Scalar[pl.INDEX],
):
    _score_prefix_cube_body(
        query, query_scale, key, table, request_ids, lengths, metadata, active, route, route_mode, page_rows,
    )


@pl.jit.inline(auto_scope=False)
def _prefetch_scales(
    raw: pl.Tile[[1, _REINDEX_PANEL_ROWS * _SCALE_COUNT], pl.FP8E8M0, pl.Mem.Vec],
    key_scale: pl.Tensor, table: pl.Tensor, request: pl.Scalar[pl.INT32],
    panel: pl.Scalar[pl.INDEX], slot: pl.Scalar[pl.INDEX],
    last_page64: pl.Scalar[pl.INDEX], last_page128: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX],
):
    stage = slot // 2
    dma_event = 2 + stage
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, dma_event, core_type=pl.KernelType.AIV)
    if page_rows == 128:
        _load_scale_pages(raw, key_scale, table, request, panel, last_page128, 128)
    else:
        _load_scale_pages(raw, key_scale, table, request, panel, last_page64, 64)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, dma_event, core_type=pl.KernelType.AIV)


@pl.jit.inline(auto_scope=False)
def _score_prefix_vector_body(
    weights: pl.Tensor, key_scale: pl.Tensor, table: pl.Tensor, request_ids: pl.Tensor,
    lengths: pl.Tensor, metadata: pl.Tensor, scores: pl.Tensor, active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, page_rows: pl.Scalar[pl.INDEX],
    emit_score_bits: pl.constexpr,
):
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    # Mirror the first Mat allocation of the Cube kernel.
    lane = pl.tile.get_subblock_idx()
    pl.system.set_intra_block(1, pipe=pl.PipeType.V)
    pl.system.set_intra_block(3, pipe=pl.PipeType.V)
    pl.system.set_intra_block(5, pipe=pl.PipeType.V)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
    for stage in pl.range(2):
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 2 + stage, core_type=pl.KernelType.AIV)
    raw0: pl.Tile[[1, _REINDEX_PANEL_ROWS * _SCALE_COUNT], pl.FP8E8M0, pl.MemRef("idx_raw_scale_0"), pl.Mem.Vec] = pl.tile.create(
        [1, _REINDEX_PANEL_ROWS * _SCALE_COUNT], dtype=pl.FP8E8M0, target_memory=pl.Mem.Vec,
    )
    raw1: pl.Tile[[1, _REINDEX_PANEL_ROWS * _SCALE_COUNT], pl.FP8E8M0, pl.MemRef("idx_raw_scale_1"), pl.Mem.Vec] = pl.tile.create(
        [1, _REINDEX_PANEL_ROWS * _SCALE_COUNT], dtype=pl.FP8E8M0, target_memory=pl.Mem.Vec,
    )
    worker = pl.tile.get_block_idx()
    run_begin, first_split, end_run, end_split = score_metadata_range(metadata)
    while run_begin < active and run_begin <= end_run:
        request = pl.read(request_ids, [run_begin])
        run_end = run_begin
        visible = pl.cast(0, pl.INDEX)
        shortest = pl.cast(2147483647, pl.INDEX)
        same_request = True
        while run_end < active and same_request:
            same_request = pl.read(request_ids, [run_end]) == request
            if same_request:
                length = pl.cast(pl.read(lengths, [run_end]), pl.INDEX)
                visible = pl.max(visible, length)
                shortest = pl.min(shortest, length)
                run_end = run_end + 1
        first_panel = first_split * (_REINDEX_METADATA_SPLIT // _REINDEX_PANEL_ROWS)
        last_panel = (visible + _REINDEX_PANEL_ROWS - 1) // _REINDEX_PANEL_ROWS
        if run_begin == end_run:
            last_panel = pl.min(last_panel, end_split * (_REINDEX_METADATA_SPLIT // _REINDEX_PANEL_ROWS))
        if first_panel < last_panel:
            last_page64 = (visible - 1) // 64
            last_page128 = (visible - 1) // 128
            for q_begin in pl.range(run_begin, run_end, _REINDEX_GROUP_TOKENS):
                q_end = pl.min(run_end, q_begin + _REINDEX_GROUP_TOKENS)
                q_count = q_end - q_begin
                tile_count = (q_count + _REINDEX_QUERY_TOKENS - 1) // _REINDEX_QUERY_TOKENS
                input_weights = pl.tile.load(
                    weights, [q_begin, 0], [_REINDEX_GROUP_TOKENS, INDEX_H],
                    valid_shape=[q_count, INDEX_H], target_memory=pl.Mem.Vec,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                lead = pl.min(_REINDEX_KV_STAGES, last_panel - first_panel)
                for kv_slot in pl.range(lane, lead, 2):
                    if kv_slot < 2:
                        _prefetch_scales(raw0, key_scale, table, request, first_panel + kv_slot, kv_slot,
                                         last_page64, last_page128, page_rows)
                    else:
                        _prefetch_scales(raw1, key_scale, table, request, first_panel + kv_slot, kv_slot,
                                         last_page64, last_page128, page_rows)

                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                wide_weights = pl.cast(input_weights, pl.FP32)
                pl.system.barrier(pipe=pl.PipeType.V)
                scaled = pl.mul(wide_weights, 0.015625)
                pl.system.barrier(pipe=pl.PipeType.V)
                normalized = pl.cast(scaled, pl.BF16, mode="rint")
                weight_values = pl.reshape(pl.set_validshape(normalized, _REINDEX_GROUP_TOKENS, INDEX_H),
                                           [_REINDEX_GROUP_TOKENS * INDEX_H])
                for kv_slot in pl.range(lane, lead, 2):
                    if kv_slot < 2:
                        dma_event = 2
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, dma_event, core_type=pl.KernelType.AIV)
                        pl.tile.mark_remote_written(raw0)
                        packed = _pack_key_scales(raw0)
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, dma_event, core_type=pl.KernelType.AIV)
                        event = pl.cast(_SCALE_EVENT + kv_slot, pl.INT32)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, dma_event, core_type=pl.KernelType.AIV)
                        moved: pl.Tile[[1, _SCALE_WORDS], pl.BF16, pl.MemRef("idx_scale_l1", slots=_REINDEX_KV_STAGES)[kv_slot], pl.Mem.Mat] = pl.tile.move(
                            packed, target_memory=pl.Mem.Mat, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box,
                        )
                        pl.system.set_intra_block(event, pipe=pl.PipeType.MTE3)
                        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, dma_event, core_type=pl.KernelType.AIV)
                    else:
                        dma_event = 3
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, dma_event, core_type=pl.KernelType.AIV)
                        pl.tile.mark_remote_written(raw1)
                        packed = _pack_key_scales(raw1)
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, dma_event, core_type=pl.KernelType.AIV)
                        event = pl.cast(_SCALE_EVENT + kv_slot, pl.INT32)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, dma_event, core_type=pl.KernelType.AIV)
                        moved: pl.Tile[[1, _SCALE_WORDS], pl.BF16, pl.MemRef("idx_scale_l1", slots=_REINDEX_KV_STAGES)[kv_slot], pl.Mem.Mat] = pl.tile.move(
                            packed, target_memory=pl.Mem.Mat, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box,
                        )
                        pl.system.set_intra_block(event, pipe=pl.PipeType.MTE3)
                        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, dma_event, core_type=pl.KernelType.AIV)

                for panel in pl.range(first_panel, last_panel):
                    begin = panel * _REINDEX_PANEL_ROWS
                    panel_index = panel - first_panel
                    kv_slot = panel_index % _REINDEX_KV_STAGES
                    future = panel + _REINDEX_KV_STAGES
                    owned = future < last_panel and kv_slot % 2 == lane
                    if owned:
                        if kv_slot < 2:
                            _prefetch_scales(raw0, key_scale, table, request, future, kv_slot,
                                             last_page64, last_page128, page_rows)
                        else:
                            _prefetch_scales(raw1, key_scale, table, request, future, kv_slot,
                                             last_page64, last_page128, page_rows)
                    for q_tile in pl.range(tile_count):
                        owner = (q_tile + panel_index % 2 * (tile_count % 2)) % 2
                        if lane == owner:
                            pair = (panel_index * tile_count + q_tile) // 2
                            slot = pair % 3
                            event = pl.cast(slot * 2, pl.INT32)
                            dots: pl.Tile[
                                [3 * _REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], pl.BF16,
                                pl.MemRef("idx_dot_channel"), pl.Mem.Vec,
                            ] = pl.tile.create([3 * _REINDEX_QUERY_ROWS, _REINDEX_PANEL_ROWS], dtype=pl.BF16,
                                               target_memory=pl.Mem.Vec)
                            token_in_group = q_tile * _REINDEX_QUERY_TOKENS
                            token = q_begin + token_in_group
                            pl.system.wait_intra_block(event, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
                            pl.tile.mark_remote_written(dots)
                            dot_values = pl.reshape(dots, [3 * _REINDEX_QUERY_ROWS * _REINDEX_PANEL_ROWS])
                            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                            if token + 1 < q_end:
                                result = _reduce_prefix_panel(
                                    dot_values, weight_values, slot, token_in_group,
                                    True,
                                )
                            else:
                                result = _reduce_prefix_panel(
                                    dot_values, weight_values, slot, token_in_group,
                                    False,
                                )
                            pl.system.set_intra_block(
                                pl.cast(event + 1, pl.INT32), pipe=pl.PipeType.V,
                                core_type=pl.KernelType.AIV,
                            )
                            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0, core_type=pl.KernelType.AIV)
                            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0, core_type=pl.KernelType.AIV)
                            if emit_score_bits:
                                score_panel = pl.tile.reinterpret_view(result, pl.UINT16)
                            else:
                                score_panel = result
                            if token + 1 < q_end and begin + _REINDEX_PANEL_ROWS <= shortest:
                                scores = pl.store(score_panel, [token, begin], scores)
                            else:
                                length0 = pl.cast(pl.read(lengths, [token]), pl.INDEX)
                                count0 = pl.min(_REINDEX_PANEL_ROWS, length0 - begin)
                                if count0 > 0:
                                    line0 = pl.tile.slice(score_panel, [1, _REINDEX_PANEL_ROWS], [0, 0], valid_shape=[1, count0])
                                    scores = pl.store(line0, [token, begin], scores)
                                if token + 1 < q_end:
                                    length1 = pl.cast(pl.read(lengths, [token + 1]), pl.INDEX)
                                    count1 = pl.min(_REINDEX_PANEL_ROWS, length1 - begin)
                                    if count1 > 0:
                                        line1 = pl.tile.slice(score_panel, [1, _REINDEX_PANEL_ROWS], [1, 0], valid_shape=[1, count1])
                                        scores = pl.store(line1, [token + 1, begin], scores)
                            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
                    if owned:
                        if kv_slot < 2:
                            dma_event = 2
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, dma_event, core_type=pl.KernelType.AIV)
                            pl.tile.mark_remote_written(raw0)
                            packed = _pack_key_scales(raw0)
                            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, dma_event, core_type=pl.KernelType.AIV)
                            event = pl.cast(_SCALE_EVENT + kv_slot, pl.INT32)
                            pl.system.wait_intra_block(event, pipe=pl.PipeType.MTE3)
                            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, dma_event, core_type=pl.KernelType.AIV)
                            moved: pl.Tile[[1, _SCALE_WORDS], pl.BF16, pl.MemRef("idx_scale_l1", slots=_REINDEX_KV_STAGES)[kv_slot], pl.Mem.Mat] = pl.tile.move(
                                packed, target_memory=pl.Mem.Mat, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box,
                            )
                            pl.system.set_intra_block(event, pipe=pl.PipeType.MTE3)
                            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, dma_event, core_type=pl.KernelType.AIV)
                        else:
                            dma_event = 3
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, dma_event, core_type=pl.KernelType.AIV)
                            pl.tile.mark_remote_written(raw1)
                            packed = _pack_key_scales(raw1)
                            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, dma_event, core_type=pl.KernelType.AIV)
                            event = pl.cast(_SCALE_EVENT + kv_slot, pl.INT32)
                            pl.system.wait_intra_block(event, pipe=pl.PipeType.MTE3)
                            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, dma_event, core_type=pl.KernelType.AIV)
                            moved: pl.Tile[[1, _SCALE_WORDS], pl.BF16, pl.MemRef("idx_scale_l1", slots=_REINDEX_KV_STAGES)[kv_slot], pl.Mem.Mat] = pl.tile.move(
                                packed, target_memory=pl.Mem.Mat, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box,
                            )
                            pl.system.set_intra_block(event, pipe=pl.PipeType.MTE3)
                            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, dma_event, core_type=pl.KernelType.AIV)
                for kv_slot in pl.range(lane, lead, 2):
                    done = pl.cast(_SCALE_EVENT + kv_slot, pl.INT32)
                    pl.system.wait_intra_block(done, pipe=pl.PipeType.MTE3)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIV)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIV)
        run_begin = run_end
        first_split = pl.cast(0, pl.INDEX)

    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0, core_type=pl.KernelType.AIV)
    for stage in pl.range(2):
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 2 + stage, core_type=pl.KernelType.AIV)
    return scores


@pl.jit.incore(level=pl.Level.AIV)
def _score_prefix_vector(
    weights: pl.Tensor, key_scale: pl.Tensor, table: pl.Tensor, request_ids: pl.Tensor,
    lengths: pl.Tensor, metadata: pl.Tensor, scores: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, page_rows: pl.Scalar[pl.INDEX],
    emit_score_bits: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    return _score_prefix_vector_body(
        weights, key_scale, table, request_ids, lengths, metadata, scores, active,
        route, route_mode, page_rows, emit_score_bits,
    )


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _score_prefix_group(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, key: pl.Tensor, key_scale: pl.Tensor,
    table: pl.Tensor, request_ids: pl.Tensor, lengths: pl.Tensor, metadata: pl.Tensor,
    scores: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, page_rows: pl.Scalar[pl.INDEX],
    emit_score_bits: pl.constexpr,
):
    _score_prefix_cube(query, query_scale, key, table, request_ids, lengths, metadata, active, route, route_mode,
                page_rows)
    return _score_prefix_vector(weights, key_scale, table, request_ids, lengths, metadata, scores, active, route, route_mode,
                         page_rows, emit_score_bits)


_MAX_SCORES=16640
_PREFIX_PAGES=CANDIDATE_TOPK_BLOCKS//16
_PREFIX_ROWS=_PREFIX_PAGES*128
_VIRTUAL_TABLE_COLS=144


@pl.jit.incore(level=pl.Level.AIV)
def _prepare_virtual(
    table: pl.Tensor, lengths: pl.Tensor,
    new_table: pl.Out[pl.Tensor[[T_DYN, _VIRTUAL_TABLE_COLS], pl.INT32]],
    new_lengths: pl.Out[pl.Tensor[[T_DYN], pl.INT32]],
    active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr,
):
    worker=pl.tile.get_block_idx()
    requests=pl.tensor.dim(table,0)
    fill_lengths = pl.cast(1, pl.INT32)
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            requests = pl.cast(0, pl.INDEX)
            fill_lengths = pl.cast(0, pl.INT32)
    tokens=pl.tensor.dim(lengths,0)
    for request in pl.range(worker,requests,64):
        prefix=pl.tile.load(table,[request,0],[1,_PREFIX_PAGES],target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2,pl.PipeType.MTE3,0)
        pl.system.wait_flag(pl.PipeType.MTE2,pl.PipeType.MTE3,0)
        new_table=pl.store(prefix,[request,0],new_table)
        pl.system.set_flag(pl.PipeType.MTE3,pl.PipeType.MTE2,3)
        pl.system.wait_flag(pl.PipeType.MTE3,pl.PipeType.MTE2,3)
        first=pl.read(lengths,[request*6])
        last=pl.tile.load(table,[request,(first-1)//128],[1,16],valid_shape=[1,1],target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2,pl.PipeType.MTE3,2)
        pl.system.wait_flag(pl.PipeType.MTE2,pl.PipeType.MTE3,2)
        new_table=pl.store(pl.tile.slice(last,[1,16],[0,0],valid_shape=[1,1]),[request,_PREFIX_PAGES],new_table)
        pl.system.set_flag(pl.PipeType.MTE3,pl.PipeType.MTE2,0)
        pl.system.wait_flag(pl.PipeType.MTE3,pl.PipeType.MTE2,0)
    lengths_flat=pl.tensor.view(lengths,[1,tokens])
    out=pl.tensor.view(new_lengths,[1,tokens])
    for row in pl.range(worker*16,active,64*16):
        count=pl.min(16,pl.cast(active,pl.INDEX)-row)
        raw=pl.tile.load(lengths_flat,[0,row],[1,16],valid_shape=[1,count],target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2,pl.PipeType.V,1)
        pl.system.wait_flag(pl.PipeType.MTE2,pl.PipeType.V,1)
        padded=pl.tile.fillpad_inplace(raw,pad_value=pl.PadValue.zero)
        values=pl.reshape(pl.set_validshape(padded,1,16),[16])
        translated=pl.tile.create([16],dtype=pl.INT32,target_memory=pl.Mem.Vec)
        pl.system.barrier(pipe=pl.PipeType.V)
        with pl.reg_scope():
            mask=pl.reg.full_mask(lanes=16)
            src=pl.reg.load(values,lanes=16)
            rest=pl.reg.bitwise_and(pl.reg.adds(src,-1,mask),pl.reg.broadcast(127,lanes=16,dtype=pl.INT32),mask)
            candidate_len=pl.reg.adds(rest,_PREFIX_ROWS+1,mask)
            candidate_len=pl.reg.mul(candidate_len,pl.reg.broadcast(fill_lengths,lanes=16,dtype=pl.INT32),mask)
            translated=pl.reg.store(translated,0,candidate_len)
        pl.system.set_flag(pl.PipeType.V,pl.PipeType.MTE3,1)
        pl.system.wait_flag(pl.PipeType.V,pl.PipeType.MTE3,1)
        out=pl.store(pl.tile.slice(pl.reshape(translated,[1,16]),[1,16],[0,0],valid_shape=[1,count]),[0,row],out)
        pl.system.set_flag(pl.PipeType.MTE3,pl.PipeType.MTE2,1)
        pl.system.wait_flag(pl.PipeType.MTE3,pl.PipeType.MTE2,1)
    return new_table,new_lengths


@pl.jit.inline(auto_scope=False)
def _select_compact_prefix_body(scores: pl.Tensor, lengths: pl.Tensor, table: pl.Tensor, ids: pl.Tensor,
                  output: pl.Tensor[[T_DYN, 512], pl.INT32], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr,
):
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    worker = pl.tile.get_block_idx()
    requests = pl.tensor.dim(table, 0)
    page_count = pl.min(144, pl.tensor.dim(table, 1))
    for token in pl.range(worker, active, 64):
        valid = pl.max(0, pl.min(pl.read(lengths, [token]), pl.tensor.dim(scores, 1)))
        request = pl.read(ids, [token])
        result = pl.tile.full([INDEX_TOPK], dtype=pl.INT32, value=-1)
        if valid > 0 and 0 <= request and request < requests:
            cols = (valid + 255) // 256 * 256
            row = pl.tile.load(scores, [token, 0], [1, _MAX_SCORES], valid_shape=[1, valid], target_memory=pl.Mem.Vec)
            table_info = pl.tile.load(table, [request, 0], [1, 144], valid_shape=[1, page_count], target_memory=pl.Mem.Vec)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            row_pad = pl.tile.fillpad_inplace(row, pad_value=pl.PadValue.zero)
            vals = pl.reshape(pl.set_validshape(row_pad, 1, _MAX_SCORES), [_MAX_SCORES])
            page_pad = pl.tile.fillpad_inplace(table_info, pad_value=pl.PadValue.zero)
            pl.system.barrier(pipe=pl.PipeType.V)
            pages = pl.reshape(pl.set_validshape(page_pad, 1, 144), [144])
            rank = pl.tile.create([_MAX_SCORES], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            valid32 = pl.cast(valid, pl.INT32)
            high_hist = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=128)
                all_bytes = pl.reg.full_mask(lanes=256)
                sign = pl.reg.broadcast(0x8000, lanes=128, dtype=pl.UINT16)
                invalid = pl.reg.broadcast(127, lanes=128, dtype=pl.UINT16)
                hole_begin = pl.reg.broadcast(16376, lanes=128, dtype=pl.UINT16)
                hole_end = pl.reg.broadcast(16384, lanes=128, dtype=pl.UINT16)
                initial = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT16)
                for step, (running,) in pl.hardware_loop(cols // 256, init_values=(initial,)):
                    offset = step * 256
                    pair_hist = running
                    for pair in pl.unroll(2):
                        start = offset + pair * 128
                        dots = pl.reg.load(vals, start, lanes=128)
                        bits = pl.reg.interpret_cast(dots, dtype=pl.UINT16)
                        signed = pl.reg.interpret_cast(bits, dtype=pl.INT16)
                        neg = pl.reg.interpret_cast(pl.reg.shift_rights(signed, 15, full), dtype=pl.UINT16)
                        order = pl.reg.bitwise_xor(bits, pl.reg.bitwise_or(sign, neg, full), full)
                        live = pl.reg.active_mask(pl.min(128, pl.max(0, valid32 - start)), lanes=128)
                        lane = pl.reg.interpret_cast(pl.reg.index_gen(pl.cast(start, pl.INT16), lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
                        before = pl.reg.compare(lane, hole_begin, live, predicate="lt")
                        after = pl.reg.compare(lane, hole_end, live, predicate="ge")
                        order = pl.reg.select(pl.reg.mask_or(before, after), order, invalid)
                        _written = pl.reg.store(rank, start, order)
                        bytes_ = pl.reg.interpret_cast(order, dtype=pl.UINT8)
                        _low, high = pl.reg.dintlv(bytes_, bytes_, all_bytes)
                        half = pl.reg.active_mask(128, lanes=256)
                        pair_hist = pl.reg.chist(pair_hist, high, half)
                    h = pl.yield_(pair_hist)
                _hist = pl.reg.store(high_hist, 0, h)
            positions = pl.tile.full([INDEX_TOPK], dtype=pl.UINT16, value=65535)
            scratch = pl.tile.create([_MAX_SCORES], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            positions = select_prefix_positions(rank, high_hist, positions, scratch, cols, INDEX_TOPK, 127, _MAX_SCORES)
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=64)
                missing = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                inner_mask = pl.reg.broadcast(127, lanes=64, dtype=pl.INT32)
                for step in pl.hardware_loop(INDEX_TOPK // 64):
                    raw = pl.reg.load(positions, step * 64, lanes=64)
                    logical = pl.reg.interpret_cast(pl.reg.convert(raw, dtype=pl.UINT32), dtype=pl.INT32)
                    chosen = pl.reg.compares(logical, valid32, mask, predicate="lt")
                    page_index = pl.reg.interpret_cast(pl.reg.shift_rights(logical, 7, mask), dtype=pl.UINT32)
                    page = pl.reg.gather(pages, page_index, chosen)
                    phys = pl.reg.add(pl.reg.shift_lefts(page, 7, mask), pl.reg.bitwise_and(logical, inner_mask, mask), mask)
                    _picked = pl.reg.store(result, step * 64, pl.reg.select(chosen, phys, missing))
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        output = pl.store(pl.reshape(result, [1, INDEX_TOPK]), [token, 0], output)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    return output


@pl.jit.incore(level=pl.Level.AIV)
def _select_compact_prefix(scores: pl.Tensor, lengths: pl.Tensor, table: pl.Tensor, ids: pl.Tensor,
                  output: pl.Out[pl.Tensor[[T_DYN, 512], pl.INT32]], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr,
):
    return _select_compact_prefix_body(scores, lengths, table, ids, output, active, route, route_mode)


# Sparse Reindex


_REINDEX_MAX_GATHER_TABLE_PAGES = 16384
_HALF = _REINDEX_PANEL_BLOCKS // 2


@pl.jit.inline(auto_scope=False)
def _pack_offsets(
    pool_ids: pl.Tensor, table: pl.Tensor, token: pl.Scalar[pl.INDEX],
    request: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX], visible: pl.Scalar[pl.INT32],
    blocks: pl.Scalar[pl.INDEX], pages: pl.Scalar[pl.INT32],
):
    table_width = pl.tensor.dim(table, 1)
    ids = pl.tile.load(pool_ids, [token, 0], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, count], target_memory=pl.Mem.Vec)
    table_tile = pl.tile.load(table, [request, 0], [1, _REINDEX_MAX_GATHER_TABLE_PAGES], valid_shape=[1, table_width], target_memory=pl.Mem.Vec)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    ids = pl.tile.fillpad_inplace(ids, pad_value=pl.PadValue.zero)
    flat_ids = pl.reshape(pl.set_validshape(ids, 1, CANDIDATE_TOPK_BLOCKS), [CANDIDATE_TOPK_BLOCKS])
    flat_table = pl.reshape(pl.set_validshape(table_tile, 1, _REINDEX_MAX_GATHER_TABLE_PAGES), [_REINDEX_MAX_GATHER_TABLE_PAGES])
    offsets = pl.tile.create([CANDIDATE_TOPK_BLOCKS], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    count32 = pl.cast(count, pl.INT32)
    table_width32 = pl.cast(table_width, pl.INT32)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        invalid = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
        low_bits = pl.reg.broadcast(15, lanes=64, dtype=pl.INT32)
        for segment in pl.hardware_loop(blocks // 64):
            offset = segment * 64
            values = pl.reg.load(flat_ids, offset, lanes=64)
            logical_rows = pl.reg.shift_lefts(values, 3, mask)
            page = pl.reg.shift_rights(values, 4, mask)
            index = pl.reg.index_gen(pl.cast(offset, pl.INT32), lanes=64, dtype=pl.INT32)
            live = pl.reg.compares(index, count32, mask, predicate="lt")
            live = pl.reg.compares(values, 0, live, predicate="ge")
            live = pl.reg.compares(logical_rows, visible, live, predicate="lt")
            live = pl.reg.compares(page, table_width32, live, predicate="lt")
            page_index = pl.reg.interpret_cast(page, dtype=pl.UINT32)
            page_value = pl.reg.gather(flat_table, page_index, live)
            live = pl.reg.compares(page_value, 0, live, predicate="ge")
            live = pl.reg.compares(page_value, pages, live, predicate="lt")
            page_block = pl.reg.shift_lefts(page_value, 4, mask)
            inner_block = pl.reg.bitwise_and(values, low_bits, mask)
            physical = pl.reg.add(page_block, inner_block, mask)
            physical = pl.reg.select(live, physical, invalid)
            _stored = pl.reg.store(offsets, offset, physical)
    return flat_ids, offsets


@pl.jit.inline(auto_scope=False)
def _gather_half(
    offsets: pl.Tile[[CANDIDATE_TOPK_BLOCKS], pl.INT32, pl.Mem.Vec],
    key: pl.Tensor, key_scale: pl.Tensor, ring_keys: pl.Tensor, ring_scales: pl.Tensor,
    panel: pl.Scalar[pl.INDEX], slot: pl.Scalar[pl.INDEX], lane: pl.Scalar[pl.INDEX],
    worker: pl.Scalar[pl.INDEX],
    generic_layout: pl.constexpr,
):
    cache_blocks = pl.tensor.dim(key, 0)
    if not generic_layout:
        cache_blocks = cache_blocks * 16
    keys = pl.tensor.view(key, [cache_blocks, 512])
    scales = pl.tensor.view(key_scale, [cache_blocks, 32])
    key_tile: pl.Tile[
        [_HALF, 512], pl.UINT8, pl.MemRef("pack_key", slots=2)[slot], pl.Mem.Vec,
    ] = pl.tile.create([_HALF, 512], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    scale_tile: pl.Tile[
        [_HALF, 32], pl.FP8E8M0, pl.MemRef("pack_scale", slots=2)[slot], pl.Mem.Vec,
    ] = pl.tile.create([_HALF, 32], dtype=pl.FP8E8M0, target_memory=pl.Mem.Vec)
    addresses = pl.tile.reinterpret_view(offsets, pl.INT64, shape=[CANDIDATE_TOPK_BLOCKS // 2])
    base = (panel * _REINDEX_PANEL_BLOCKS + lane * _HALF) // 2
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4 + slot)
    for packet in pl.range(_HALF // 16):
        for pair_in_packet in pl.unroll(8):
            pair = packet * 8 + pair_in_packet
            address_pair = pl.tile.read(addresses, [base + pair])
            first = pl.cast(pl.max(0, pl.cast(address_pair, pl.INT32)), pl.INDEX)
            second = pl.cast(pl.max(0, pl.cast(address_pair >> pl.cast(32, pl.INT64), pl.INT32)), pl.INDEX)
            if second > first:
                key_pair = pl.tensor.view(keys, [2, 512], offsets=[first, 0], steps=[second - first, 1])
                scale_pair = pl.tensor.view(scales, [2, 32], offsets=[first, 0], steps=[second - first, 1])
                pl.tile.gather_row(key_tile, key_pair, [pair * 2, 0], [0, 0], [2, 512])
                pl.tile.gather_row(scale_tile, scale_pair, [pair * 2, 0], [0, 0], [2, 32])
            else:
                pl.tile.gather_row(key_tile, keys, [pair * 2, 0], [first, 0], [1, 512])
                pl.tile.gather_row(key_tile, keys, [pair * 2 + 1, 0], [second, 0], [1, 512])
                pl.tile.gather_row(scale_tile, scales, [pair * 2, 0], [first, 0], [1, 32])
                pl.tile.gather_row(scale_tile, scales, [pair * 2 + 1, 0], [second, 0], [1, 32])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 4 + slot)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 4 + slot)
    rest = (worker * 2 + slot) * _REINDEX_PANEL_BLOCKS + lane * _HALF
    _keys_out = pl.store(key_tile, [rest, 0], ring_keys)
    _scales_out = pl.store(scale_tile, [rest, 0], ring_scales)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4 + slot)


@pl.jit.incore(level=pl.Level.AIV)
def _plan_panels(counts: pl.Tensor, pools: pl.Tensor, ids: pl.Tensor, table: pl.Tensor,
                 ranges: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr,
):
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    worker = pl.tile.get_block_idx()
    capacity = pl.tensor.dim(pools, 1)
    requests = pl.tensor.dim(table, 0)
    total = pl.cast(0, pl.INDEX)
    for token in pl.range(active):
        request = pl.read(ids, [token])
        if 0 <= request and request < requests:
            count = pl.max(0, pl.min(pl.read(counts, [token]), capacity))
            total = total + (count + _REINDEX_PANEL_BLOCKS - 1) // _REINDEX_PANEL_BLOCKS
    workers = pl.tile.get_block_num()
    first = total * worker // workers
    stop = total * (worker + 1) // workers
    first_token = pl.cast(active, pl.INDEX)
    last_token = pl.cast(active, pl.INDEX)
    first_panel = pl.cast(0, pl.INDEX)
    last_panel = pl.cast(0, pl.INDEX)
    if stop > first:
        prefix = pl.cast(0, pl.INDEX)
        for token in pl.range(active):
            request = pl.read(ids, [token])
            if 0 <= request and request < requests:
                count = pl.max(0, pl.min(pl.read(counts, [token]), capacity))
                after = prefix + (count + _REINDEX_PANEL_BLOCKS - 1) // _REINDEX_PANEL_BLOCKS
                if prefix <= first and first < after:
                    first_token = token
                    first_panel = first - prefix
                if prefix < stop and stop <= after:
                    last_token = token
                    last_panel = stop - prefix
                prefix = after
    pl.write(ranges, [worker, 0], pl.cast(first_token, pl.INT32))
    pl.write(ranges, [worker, 1], pl.cast(last_token, pl.INT32))
    pl.write(ranges, [worker, 2], pl.cast(first_panel, pl.INT32))
    pl.write(ranges, [worker, 3], pl.cast(last_panel, pl.INT32))
    return ranges


@pl.jit.incore(level=pl.Level.AIC)
def _matrix(
    query: pl.Tensor, query_scale: pl.Tensor, pool_counts: pl.Tensor,
    ids: pl.Tensor, table: pl.Tensor, pool_ids: pl.Tensor,
    ring_keys: pl.Tensor, ring_scales: pl.Tensor, ranges: pl.Tensor, active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr,
):
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    worker = pl.tile.get_block_idx()
    if worker >= 32:
        active = pl.cast(0, pl.INT32)
        worker = pl.cast(31, pl.INDEX)
    q_rows = pl.tensor.dim(query, 0) * 32
    q_bytes = pl.tensor.view(query, [q_rows, 64])
    q_scales = pl.tensor.view(query_scale, [q_rows, 4], layout=pl.MX_A_ND)
    ring_rows = _REINDEX_WORKERS * 2 * _REINDEX_PANEL_ROWS
    gathered = pl.tensor.view(ring_keys, [ring_rows, 64])
    gathered_scales = pl.tensor.view(ring_scales, [ring_rows, 4], layout=pl.MX_A_ND)
    capacity = pl.tensor.dim(pool_ids, 1)
    requests = pl.tensor.dim(table, 0)
    first_token = pl.cast(pl.read(ranges, [worker, 0]), pl.INDEX)
    last_token = pl.cast(pl.read(ranges, [worker, 1]), pl.INDEX)
    range_first = pl.cast(pl.read(ranges, [worker, 2]), pl.INDEX)
    range_last = pl.cast(pl.read(ranges, [worker, 3]), pl.INDEX)
    for token in pl.range(first_token, pl.min(last_token + 1, pl.cast(active, pl.INDEX))):
        request = pl.read(ids, [token])
        count = pl.cast(pl.max(0, pl.min(pl.read(pool_counts, [token]), capacity)), pl.INDEX)
        if request < 0 or request >= requests:
            count = pl.cast(0, pl.INDEX)
        panels = (count + _REINDEX_PANEL_BLOCKS - 1) // _REINDEX_PANEL_BLOCKS
        start_panel = pl.cast(0, pl.INDEX)
        end_panel = panels
        if token == first_token:
            start_panel = range_first
        if token == last_token:
            end_panel = range_last
        local_panels = end_panel - start_panel
        if local_panels > 0:
            raw_q: pl.Tile[[32, 64], pl.UINT8, pl.MemRef("query_payload"), pl.Mem.Mat] = pl.tile.load(
                q_bytes, [token * 32, 0], [32, 64], target_memory=pl.Mem.Mat,
            )
            raw_scale = pl.tile.load(q_scales, [token * 32, 0], [32, 4], target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            fp4_q: pl.Tile[[16, 128], pl.FP4E2M1X2, pl.MemRef("query_payload"), pl.Mem.Mat] = pl.tile.create(
                [16, 128], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat,
            )
            left = pl.tile.move(pl.set_validshape(fp4_q, 16, 128), target_memory=pl.Mem.Left)
            left_scale = pl.tile.extract(raw_scale, 0, 0, [32, 4], target_memory=pl.Mem.LeftScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
            for cube_slot in pl.range(2):
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 2 + cube_slot)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 2 + cube_slot)
            for panel in pl.range(start_panel, end_panel):
                local_panel = panel - start_panel
                slot = local_panel % 2
                event = pl.cast(slot * 2, pl.INT32)
                pl.system.wait_intra_block(pl.cast(8 + event, pl.INT32), pipe=pl.PipeType.MTE2)
                pl.system.wait_intra_block(pl.cast(24 + event, pl.INT32), pipe=pl.PipeType.MTE2)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
                start = (worker * 2 + slot) * _REINDEX_PANEL_ROWS
                raw_key: pl.Tile[[_REINDEX_PANEL_ROWS, 64], pl.UINT8, pl.MemRef("key_payload"), pl.Mem.Mat] = pl.tile.load(
                    gathered, [start, 0], [_REINDEX_PANEL_ROWS, 64], target_memory=pl.Mem.Mat,
                )
                scales = pl.tile.load(gathered_scales, [start, 0], [_REINDEX_PANEL_ROWS, 4], target_memory=pl.Mem.Mat)
                pl.system.set_intra_block(pl.cast(9 + event, pl.INT32), pipe=pl.PipeType.MTE2)
                pl.system.set_intra_block(pl.cast(25 + event, pl.INT32), pipe=pl.PipeType.MTE2)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 2 + slot)
                fp4_key: pl.Tile[[_REINDEX_PANEL_ROWS // 2, 128], pl.FP4E2M1X2, pl.MemRef("key_payload"), pl.Mem.Mat] = pl.tile.create(
                    [_REINDEX_PANEL_ROWS // 2, 128], dtype=pl.FP4E2M1X2, target_memory=pl.Mem.Mat,
                )
                right: pl.Tile[[128, _REINDEX_PANEL_ROWS // 2], pl.FP4E2M1X2, pl.MemRef("right_payload", slots=2)[slot], pl.Mem.Right] = pl.tile.move(
                    pl.tile.transpose_view(fp4_key), target_memory=pl.Mem.Right,
                )
                right_scale: pl.Tile[[4, _REINDEX_PANEL_ROWS], pl.FP8E8M0, pl.MemRef("right_scales", slots=2)[slot], pl.Mem.RightScale] = pl.tile.move(
                    pl.tile.transpose_view(scales), target_memory=pl.Mem.RightScale,
                )
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 2 + slot)
                dot: pl.Tile[[32, _REINDEX_PANEL_ROWS], pl.FP32, pl.MemRef("products", slots=2)[slot], pl.Mem.Acc] = pl.matmul_mx(
                    left, left_scale, right, right_scale,
                )
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 2 + slot)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 2 + slot)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 2 + slot)
                if local_panel >= 2:
                    pl.system.wait_intra_block(pl.cast(17 + event, pl.INT32), pipe=pl.PipeType.FIX)
                target: pl.Tile[[32, _REINDEX_PANEL_ROWS], pl.BF16, pl.MemRef("mailbox", slots=2)[slot], pl.Mem.Vec] = pl.tile.create(
                    [32, _REINDEX_PANEL_ROWS], dtype=pl.BF16, target_memory=pl.Mem.Vec,
                )
                pl.tpush_to_aiv(dot, split=0, dst=target, aiv_subblockid=1)
                pl.system.set_intra_block(pl.cast(16 + event, pl.INT32), pipe=pl.PipeType.FIX)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 2 + slot)
            for slot in pl.range(pl.min(2, local_panels)):
                pl.system.wait_intra_block(pl.cast(17 + 2 * slot, pl.INT32), pipe=pl.PipeType.FIX)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
            for cube_slot in pl.range(2):
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 2 + cube_slot)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 2 + cube_slot)


_PLAN_WIDTH = 2 * CANDIDATE_TOPK_BLOCKS


@pl.jit.incore(level=pl.Level.AIV)
def _plan_gather_addresses(
    keys: pl.Tensor, table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor, pools: pl.Tensor,
    counts: pl.Tensor, placement: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32], route: pl.Tensor, route_mode: pl.constexpr,
):
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    worker = pl.tile.get_block_idx()
    pages = pl.cast(pl.tensor.dim(keys, 0), pl.INT32)
    requests = pl.tensor.dim(table, 0)
    capacity = pl.tensor.dim(pools, 1)
    for token in pl.range(worker, active, 64):
        request = pl.cast(pl.read(ids, [token]), pl.INDEX)
        visible = pl.cast(pl.max(0, pl.read(lengths, [token])), pl.INT32)
        count = pl.cast(pl.max(0, pl.min(pl.read(counts, [token]), capacity)), pl.INDEX)
        if 0 <= request and request < requests and count > 0:
            blocks = (count + _REINDEX_PANEL_BLOCKS - 1) // _REINDEX_PANEL_BLOCKS * _REINDEX_PANEL_BLOCKS
            logical, offsets = _pack_offsets(pools, table, token, request, count, visible, blocks, pages)
            lengths_tile = pl.tile.create([CANDIDATE_TOPK_BLOCKS], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            pl.system.barrier(pipe=pl.PipeType.V)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=64)
                visible_rows = pl.reg.broadcast(visible, lanes=64, dtype=pl.INT32)
                empty = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                for segment in pl.hardware_loop(blocks // 64):
                    start = segment * 64
                    block = pl.reg.load(logical, start, lanes=64)
                    address = pl.reg.load(offsets, start, lanes=64)
                    logical_start = pl.reg.shift_lefts(block, 3, full)
                    remainder = pl.reg.sub(visible_rows, logical_start, full)
                    bounded = pl.reg.maximums(pl.reg.minimums(remainder, 8, full), 0, full)
                    live = pl.reg.compares(address, 0, full, predicate="ge")
                    length = pl.reg.select(live, bounded, empty)
                    _limits = pl.reg.store(lengths_tile, start, length)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            offsets_row = pl.tile.slice(pl.reshape(offsets, [1, CANDIDATE_TOPK_BLOCKS]), [1, CANDIDATE_TOPK_BLOCKS], [0, 0], valid_shape=[1, blocks])
            lengths_row = pl.tile.slice(pl.reshape(lengths_tile, [1, CANDIDATE_TOPK_BLOCKS]), [1, CANDIDATE_TOPK_BLOCKS], [0, 0], valid_shape=[1, blocks])
            placement = pl.store(offsets_row, [token, 0], placement)
            placement = pl.store(lengths_row, [token, CANDIDATE_TOPK_BLOCKS], placement)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
    return placement


@pl.jit.incore(level=pl.Level.AIV)
def _plan_generic_gather_addresses(
    table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor, pools: pl.Tensor, counts: pl.Tensor,
    placement: pl.Out[pl.Tensor], pages: pl.Scalar[pl.INDEX], page_rows: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
):
    """Map blocks without loading a full page table into UB."""
    page_blocks = pl.cast(page_rows // CANDIDATE_BLOCK_SIZE, pl.INT32)
    table_width = pl.tensor.dim(table, 1)
    requests = pl.tensor.dim(table, 0)
    capacity = pl.tensor.dim(pools, 1)
    worker = pl.tile.get_block_idx()
    for token in pl.range(worker, active, pl.tile.get_block_num()):
        request = pl.read(ids, [token])
        visible = pl.max(0, pl.read(lengths, [token]))
        count = pl.max(0, pl.min(pl.read(counts, [token]), capacity))
        if 0 <= request and request < requests:
            padded = (count + _REINDEX_PANEL_BLOCKS - 1) // _REINDEX_PANEL_BLOCKS * _REINDEX_PANEL_BLOCKS
            for slot in pl.range(padded):
                physical = pl.cast(-1, pl.INT32)
                limit = pl.cast(0, pl.INT32)
                if slot < count:
                    block = pl.read(pools, [token, slot])
                    if 0 <= block and block < (visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE:
                        page = block // page_blocks
                        if page < table_width:
                            mapped = pl.read(table, [request, page])
                            if 0 <= mapped and mapped < pages:
                                physical = mapped * page_blocks + block % page_blocks
                                limit = pl.cast(pl.min(CANDIDATE_BLOCK_SIZE, visible - block * CANDIDATE_BLOCK_SIZE), pl.INT32)
                pl.write(placement, [token, slot], physical)
                pl.write(placement, [token, CANDIDATE_TOPK_BLOCKS + slot], limit)
    pl.system.fence()
    return placement


@pl.jit.inline(auto_scope=False)
def _reduce_sparse_panel(
    dots: pl.Tile[[2 * 32 * _REINDEX_PANEL_ROWS], pl.BF16, pl.Mem.Vec],
    weights: pl.Tile[[32], pl.BF16, pl.Mem.Vec],
    validity: pl.Tile[[CANDIDATE_TOPK_BLOCKS], pl.UINT16, pl.Mem.Vec],
    rank_cache: pl.Tile[[_REINDEX_POOL_ROWS], pl.UINT16, pl.Mem.Vec],
    panel: pl.Scalar[pl.INDEX], local_panel: pl.Scalar[pl.INDEX], slot: pl.Scalar[pl.INDEX],
):
    with pl.reg_scope():
        zero = pl.reg.broadcast(0.0, lanes=128, dtype=pl.BF16)
        for head, (sum0, sum1, sum2, sum3) in pl.hardware_loop(32, init_values=(zero, zero, zero, zero)):
            base = (slot * 32 + head) * _REINDEX_PANEL_ROWS
            weight = pl.reg.broadcast(pl.reg.load(weights, head, lanes=1), lanes=128, dtype=pl.BF16)
            dot0 = pl.reg.load(dots, base, lanes=128)
            dot1 = pl.reg.load(dots, base + 128, lanes=128)
            dot2 = pl.reg.load(dots, base + 256, lanes=128)
            dot3 = pl.reg.load(dots, base + 384, lanes=128)
            out0, out1, out2, out3 = pl.yield_(
                pl.reg.mula(sum0, pl.reg.maximum(dot0, zero), weight),
                pl.reg.mula(sum1, pl.reg.maximum(dot1, zero), weight),
                pl.reg.mula(sum2, pl.reg.maximum(dot2, zero), weight),
                pl.reg.mula(sum3, pl.reg.maximum(dot3, zero), weight),
            )
        mask = pl.reg.full_mask(lanes=128)
        sign = pl.reg.broadcast(0x8000, lanes=128, dtype=pl.UINT16)
        invalid = pl.reg.broadcast(127, lanes=128, dtype=pl.UINT16)
        inner_mask = pl.reg.broadcast(7, lanes=128, dtype=pl.UINT16)
        for chunk in pl.unroll(4):
            if chunk == 0:
                acc = out0
            elif chunk == 1:
                acc = out1
            elif chunk == 2:
                acc = out2
            else:
                acc = out3
            acc = pl.reg.add(acc, zero)
            signed_pos = pl.reg.index_gen(pl.cast(panel * _REINDEX_PANEL_ROWS + chunk * 128, pl.INT16),
                                          lanes=128, dtype=pl.INT16)
            pos = pl.reg.interpret_cast(signed_pos, dtype=pl.UINT16)
            block = pl.reg.shift_rights(pos, 3, mask)
            limit = pl.reg.gather(validity, block, mask)
            within = pl.reg.bitwise_and(pos, inner_mask, mask)
            valid = pl.reg.compare(within, limit, mask, predicate="lt")
            bits = pl.reg.interpret_cast(acc, dtype=pl.UINT16)
            signed = pl.reg.interpret_cast(bits, dtype=pl.INT16)
            sign_plane = pl.reg.interpret_cast(pl.reg.shift_rights(signed, 15, mask), dtype=pl.UINT16)
            ranks = pl.reg.bitwise_xor(bits, pl.reg.bitwise_or(sign_plane, sign, mask), mask)
            ranks = pl.reg.select(valid, ranks, invalid)
            rank_cache = pl.reg.store(rank_cache, local_panel * _REINDEX_PANEL_ROWS + chunk * 128, ranks)
    return rank_cache


@pl.jit.inline(auto_scope=False)
def _select_packed_in_mix(
    ranks: pl.Tensor, placement: pl.Tensor, pool_counts: pl.Tensor, pool_ids: pl.Tensor,
    table: pl.Tensor, request_ids: pl.Tensor, output: pl.Tensor[[T_DYN, 512], pl.INT32], active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, worker: pl.Scalar[pl.INDEX],
):
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    capacity = pl.tensor.dim(pool_ids, 1)
    requests = pl.tensor.dim(table, 0)
    for token in pl.range(worker, active, pl.tile.get_block_num() * 2):
        count = pl.cast(pl.max(0, pl.min(pl.read(pool_counts, [token]), capacity)), pl.INDEX)
        request = pl.read(request_ids, [token])
        result = pl.tile.full([INDEX_TOPK], dtype=pl.INT32, value=-1)
        if count > 0 and 0 <= request and request < requests:
            panels = (count + _REINDEX_PANEL_BLOCKS - 1) // _REINDEX_PANEL_BLOCKS
            width = panels * _REINDEX_PANEL_ROWS
            r = pl.tile.load(ranks, [token, 0], [1, _REINDEX_POOL_ROWS], valid_shape=[1, width], target_memory=pl.Mem.Vec)
            map_tile = pl.tile.load(placement, [token, 0], [1, CANDIDATE_TOPK_BLOCKS],
                                    valid_shape=[1, panels * _REINDEX_PANEL_BLOCKS], target_memory=pl.Mem.Vec)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            values = pl.reshape(pl.set_validshape(r, 1, _REINDEX_POOL_ROWS), [_REINDEX_POOL_ROWS])
            high_hist = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            rank_bytes = pl.tile.reinterpret_view(values, pl.UINT8, shape=[2 * _REINDEX_POOL_ROWS])
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=256)
                initial = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT16)
                for chunk, (even, odd) in pl.hardware_loop(width // 512, init_values=(initial, initial)):
                    column = chunk * 1024
                    _, hi0 = pl.reg.dintlv(pl.reg.load(rank_bytes, column, lanes=256),
                                          pl.reg.load(rank_bytes, column + 256, lanes=256), mask)
                    _, hi1 = pl.reg.dintlv(pl.reg.load(rank_bytes, column + 512, lanes=256),
                                          pl.reg.load(rank_bytes, column + 768, lanes=256), mask)
                    hist0, hist1 = pl.yield_(pl.reg.chist(even, hi0, mask), pl.reg.chist(odd, hi1, mask))
                _histogram = pl.reg.store(high_hist, 0, pl.reg.add(hist0, hist1, mask))
            positions = pl.tile.full([INDEX_TOPK], dtype=pl.UINT16, value=65535)
            scratch = pl.tile.create([_REINDEX_POOL_ROWS], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            positions = _select_vector(values, high_hist, positions, scratch, width, auto_vf_sync=False)
            width32 = pl.cast(width, pl.INT32)
            pl.system.barrier(pipe=pl.PipeType.V)
            block_map = pl.reshape(pl.set_validshape(map_tile, 1, CANDIDATE_TOPK_BLOCKS), [CANDIDATE_TOPK_BLOCKS])
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=64)
                negative = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                low = pl.reg.broadcast(7, lanes=64, dtype=pl.INT32)
                for segment in pl.hardware_loop(INDEX_TOPK // 64):
                    raw = pl.reg.load(positions, segment * 64, lanes=64)
                    logical = pl.reg.interpret_cast(pl.reg.convert(raw, dtype=pl.UINT32), dtype=pl.INT32)
                    valid = pl.reg.compares(logical, width32, mask, predicate="lt")
                    block = pl.reg.shift_rights(logical, 3, mask)
                    block_index = pl.reg.interpret_cast(block, dtype=pl.UINT32)
                    base = pl.reg.gather(block_map, block_index, valid)
                    physical = pl.reg.add(pl.reg.shift_lefts(base, 3, mask), pl.reg.bitwise_and(logical, low, mask), mask)
                    _mapped = pl.reg.store(result, segment * 64, pl.reg.select(valid, physical, negative))
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        output = pl.store(pl.reshape(result, [1, INDEX_TOPK]), [token, 0], output)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    # Attention may read this output on a different core as soon as the MIX task retires.
    pl.system.fence()
    return output


@pl.jit.incore(level=pl.Level.AIV)
def _preplanned_vector(
    weights: pl.Tensor, key: pl.Tensor, key_scale: pl.Tensor, table: pl.Tensor,
    ids: pl.Tensor, lengths: pl.Tensor, pool_ids: pl.Tensor, pool_counts: pl.Tensor,
    rank_keys: pl.Out[pl.Tensor],
    placement: pl.Tensor,
    ring_keys: pl.Tensor, ring_scales: pl.Tensor, ranges: pl.Tensor, active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, output: pl.Out[pl.Tensor[[T_DYN, 512], pl.INT32]],
    generic_layout: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    if route_mode != 0:
        if pl.read(route, [0, 0]) != route_mode:
            active = pl.cast(0, pl.INT32)
    lane = pl.tile.get_subblock_idx()
    selector = pl.tile.get_block_idx() * 2 + lane
    worker = pl.min(pl.tile.get_block_idx(), 31)
    score_active = active
    if pl.tile.get_block_idx() >= 32:
        score_active = pl.cast(0, pl.INT32)
    capacity = pl.tensor.dim(pool_ids, 1)
    requests = pl.tensor.dim(table, 0)
    first_token = pl.cast(pl.read(ranges, [worker, 0]), pl.INDEX)
    last_token = pl.cast(pl.read(ranges, [worker, 1]), pl.INDEX)
    range_first = pl.cast(pl.read(ranges, [worker, 2]), pl.INDEX)
    range_last = pl.cast(pl.read(ranges, [worker, 3]), pl.INDEX)
    for token in pl.range(first_token, pl.min(last_token + 1, pl.cast(score_active, pl.INDEX))):
        req = pl.cast(pl.read(ids, [token]), pl.INDEX)
        count = pl.cast(pl.max(0, pl.min(pl.read(pool_counts, [token]), capacity)), pl.INDEX)
        if req < 0 or req >= requests:
            count = pl.cast(0, pl.INDEX)
        panels = (count + _REINDEX_PANEL_BLOCKS - 1) // _REINDEX_PANEL_BLOCKS
        start_panel = pl.cast(0, pl.INDEX)
        end_panel = panels
        if token == first_token:
            start_panel = range_first
        if token == last_token:
            end_panel = range_last
        local_panels = end_panel - start_panel
        if local_panels > 0:
            valid_blocks = panels * _REINDEX_PANEL_BLOCKS
            physical = pl.tile.load(placement, [token, 0], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, valid_blocks],
                                    target_memory=pl.Mem.Vec)
            limits = pl.tile.load(placement, [token, CANDIDATE_TOPK_BLOCKS], [1, CANDIDATE_TOPK_BLOCKS], valid_shape=[1, valid_blocks],
                                  target_memory=pl.Mem.Vec)
            expanded_weights = pl.tile.load(weights, [token, 0], [1, 32], target_memory=pl.Mem.Vec)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.S, 1)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.S, 1)
            offsets = pl.reshape(pl.set_validshape(physical, 1, CANDIDATE_TOPK_BLOCKS), [CANDIDATE_TOPK_BLOCKS])
            flat_limits = pl.reshape(pl.set_validshape(limits, 1, CANDIDATE_TOPK_BLOCKS), [CANDIDATE_TOPK_BLOCKS])
            pl.tile.mark_remote_written(flat_limits)
            validity = pl.tile.create([CANDIDATE_TOPK_BLOCKS], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                halfwords = pl.reg.full_mask(lanes=128)
                lower_half = pl.reg.active_mask(64, lanes=128)
                for segment in pl.hardware_loop(valid_blocks // 64):
                    index = segment * 64
                    raw_limits = pl.reg.load(flat_limits, index, lanes=64)
                    words = pl.reg.interpret_cast(raw_limits, dtype=pl.UINT16)
                    narrowed, _ = pl.reg.dintlv(words, words, halfwords)
                    _validity_written = pl.reg.store(validity, index, narrowed, lower_half)
            normalized = pl.reshape(pl.mul(expanded_weights, 0.015625), [32])
            for s in pl.range(2):
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4 + s)
            rank_cache = pl.tile.create([_REINDEX_POOL_ROWS], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            for step in pl.range(local_panels + 1):
                if step < local_panels:
                    next_panel = start_panel + step
                    next_slot = step % 2
                    next_event = pl.cast(next_slot * 2, pl.INT32)
                    if step >= 2:
                        pl.system.wait_intra_block(pl.cast(9 + next_event, pl.INT32), pipe=pl.PipeType.MTE2)
                    _gather_half(
                        offsets, key, key_scale, ring_keys, ring_scales, next_panel, next_slot, lane, worker,
                        generic_layout,
                    )
                    pl.system.set_intra_block(pl.cast(8 + next_event, pl.INT32), pipe=pl.PipeType.MTE3)
                if lane == 1 and step > 0:
                    local_panel = step - 1
                    panel = start_panel + local_panel
                    slot = local_panel % 2
                    event = pl.cast(slot * 2, pl.INT32)
                    dots: pl.Tile[[64, _REINDEX_PANEL_ROWS], pl.BF16, pl.MemRef("mailbox"), pl.Mem.Vec] = pl.tile.create(
                        [64, _REINDEX_PANEL_ROWS], dtype=pl.BF16, target_memory=pl.Mem.Vec,
                    )
                    pl.system.wait_intra_block(event, pipe=pl.PipeType.V)
                    pl.tile.mark_remote_written(dots)
                    rank_cache = _reduce_sparse_panel(pl.reshape(dots, [64 * _REINDEX_PANEL_ROWS]), normalized, validity,
                                               rank_cache, panel, local_panel, slot)
                    pl.system.set_intra_block(pl.cast(1 + event, pl.INT32), pipe=pl.PipeType.V)
            if lane == 1:
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                line = pl.tile.slice(pl.reshape(rank_cache, [1, _REINDEX_POOL_ROWS]), [1, _REINDEX_POOL_ROWS], [0,0],
                                     valid_shape=[1, local_panels * _REINDEX_PANEL_ROWS])
                rank_keys = pl.store(line, [token, start_panel * _REINDEX_PANEL_ROWS], rank_keys)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            for s in pl.range(pl.min(2, local_panels)):
                pl.system.wait_intra_block(pl.cast(9 + 2 * s, pl.INT32), pipe=pl.PipeType.MTE2)
            for s in pl.range(2):
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4 + s)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    # All gather/score workers publish their pieces before the final selection.
    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
    pl.system.cacheinvalid()
    pl.system.syncall(core_type=pl.KernelType.AIV)
    pl.system.cacheinvalid()
    return _select_packed_in_mix(rank_keys, placement, pool_counts, pool_ids, table, ids, output,
                                  active, route, route_mode, selector)


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _preplanned_score_group(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, key: pl.Tensor, key_scale: pl.Tensor,
    table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor, pool_ids: pl.Tensor, pool_counts: pl.Tensor,
    rank_keys: pl.Out[pl.Tensor],
    placement: pl.Tensor,
    ring_keys: pl.Tensor, ring_scales: pl.Tensor, ranges: pl.Tensor, active: pl.Scalar[pl.INT32],
    route: pl.Tensor, route_mode: pl.constexpr, output: pl.Out[pl.Tensor[[T_DYN, 512], pl.INT32]],
    generic_layout: pl.constexpr,
):
    _matrix(query, query_scale, pool_counts, ids, table, pool_ids, ring_keys, ring_scales, ranges, active, route, route_mode)
    return _preplanned_vector(weights, key, key_scale, table, ids, lengths, pool_ids, pool_counts,
                   rank_keys, placement, ring_keys, ring_scales, ranges, active, route, route_mode, output, generic_layout)


# Reindex dispatch


@pl.jit.incore(level=pl.Level.AIV)
def _reduce_reindex_route(
    flags: pl.Tensor[[_KIND_ROWS, 16], pl.INT32], modes: pl.Out[pl.Tensor[[1, 16], pl.INT32]],
    active: pl.Scalar[pl.INT32], short: pl.Scalar[pl.INT32],
):
    if short != 0:
        mode = pl.cast(1, pl.INT32)
        if active <= 1:
            mode = pl.cast(2, pl.INT32)
        else:
            for token in pl.range(active):
                if pl.read(flags, [token, 0]) == 0:
                    mode = pl.cast(2, pl.INT32)
    else:
        mode = pl.read(flags, [0, 0])
        for worker in pl.range(1, 32):
            mode = pl.max(mode, pl.read(flags, [worker, 0]))
    pl.write(modes, [0, 0], mode)
    return modes


@pl.jit.inline(auto_scope=False)
def _prepare_single_mix_route(
    keys: pl.Tensor[[INDEX_BLOCKS_DYN, 128, 1, INDEX_DIM // 2], pl.UINT8],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    ids: pl.Tensor, lengths: pl.Tensor,
    pool_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    counts: pl.Tensor, active: pl.Scalar[pl.INT32],
):
    rows = pl.cast(pl.max(active, 32), pl.INDEX)
    flags = pl.create_tensor([rows, 16], dtype=pl.INT32)
    if pl.tensor.dim(table, 1) <= 128:
        plan_short_history(keys, table, ids, lengths, pool_ids, counts, active, flags)
    else:
        cache_pages = pl.cast(pl.tensor.dim(keys, 0), pl.INT32)
        with pl.spmd(32, name_hint="detect_reindex_rows"):
            _detect_reindex_rows(table, ids, lengths, pool_ids, counts, flags, active, cache_pages, 0)
    return flags


@pl.jit.inline(auto_scope=False)
def _score_short_routes(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, keys: pl.Tensor, scales: pl.Tensor,
    table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor, output: pl.Tensor,
    pool_ids: pl.Tensor, counts: pl.Tensor, active: pl.Scalar[pl.INT32], route: pl.Tensor[[1, 16], pl.INT32],
    kinds: pl.Tensor[[_KIND_ROWS, 16], pl.INT32], route_ready: pl.Scalar[pl.TASK_ID],
):
    tokens = pl.tensor.dim(query, 0)
    width = (pl.tensor.dim(table, 1) + 1) // 2 * 256
    metadata = prepare_score_metadata(ids, lengths, active)
    dense_target = pl.reshape(output, [tokens, 512])
    short_target = pl.reshape(output, [tokens, 512])
    workers = pl.min(32, pl.system.available_cluster_count())
    if active > 1:
        dense_scores = pl.create_tensor([tokens, width], dtype=pl.UINT16)
        with pl.spmd(workers, name_hint="dense_score_and_topk", sync_start=True,
                     deps=[route_ready]):
            dense_output = _score_dense_group(query, query_scale, weights, keys, scales, table, ids, lengths, metadata,
                                              dense_scores, active, route, 1, dense_target)
    short_scores = pl.create_tensor([tokens, width], dtype=pl.UINT16)
    with pl.spmd(workers, name_hint="short_score", sync_start=True, deps=[route_ready]) as scored:
        ranks = _score_short_group(query, query_scale, weights, keys, scales, table, ids, lengths, metadata,
                                   short_scores, active, route, 2)
    cache_pages = pl.cast(pl.tensor.dim(keys, 0), pl.INT32)
    with pl.spmd(64, name_hint="short_topk", deps=[route_ready, scored]):
        selected = _select_short_history(ranks, lengths, table, ids, pool_ids, counts, short_target, active, cache_pages, kinds, route, 2)
    return selected


@pl.jit.inline(auto_scope=False)
def _score_long_routes(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, keys: pl.Tensor, scales: pl.Tensor,
    table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor, output: pl.Tensor,
    pool_ids: pl.Tensor, counts: pl.Tensor, active: pl.Scalar[pl.INT32], route: pl.Tensor[[1, 16], pl.INT32],
    route_ready: pl.Scalar[pl.TASK_ID],
):
    tokens = pl.tensor.dim(query, 0)
    prefix_target = pl.reshape(output, [tokens, 512])
    packed_target = pl.reshape(output, [tokens, 512])
    virtual_table = pl.create_tensor([tokens, _VIRTUAL_TABLE_COLS], dtype=pl.INT32)
    virtual_lengths = pl.create_tensor([tokens], dtype=pl.INT32)
    with pl.spmd(64, name_hint="map_prefix_and_latest", deps=[route_ready]) as virtual_ready:
        prepared_table, prepared_lengths = _prepare_virtual(table, lengths, virtual_table, virtual_lengths, active, route, 3)
    metadata = pl.create_tensor([33, 2], dtype=pl.INT32)
    active_rows = pl.cast(active, pl.INT64)
    with pl.spmd(1, name_hint="prefix_score_metadata", deps=[route_ready, virtual_ready]) as prefix_meta_ready:
        prefix_meta = _score_prepare(ids, prepared_lengths, metadata, METADATA, active_rows)
    prefix_scores = pl.create_tensor([tokens, _VIRTUAL_TABLE_COLS * 128], dtype=pl.BF16)
    cache_rows = pl.tensor.dim(keys, 0) * 128
    key_rows = pl.reshape(keys, [cache_rows, INDEX_DIM // 2])
    scale_rows = pl.reshape(scales, [cache_rows, INDEX_DIM // INDEX_CACHE_GROUP])
    workers = pl.min(32, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="prefix_score", sync_start=True, deps=[route_ready, prefix_meta_ready]) as prefix_scored:
        prefix_ranks = _score_prefix_group(query, query_scale, weights, key_rows, scale_rows, prepared_table, ids,
                                          prepared_lengths, prefix_meta, prefix_scores, active, route, 3, 128, False)
    with pl.spmd(64, name_hint="prefix_topk", deps=[route_ready, prefix_scored]):
        prefix_output = _select_compact_prefix(prefix_ranks, prepared_lengths, prepared_table, ids, prefix_target, active, route, 3)

    placement = pl.create_tensor([tokens, _PLAN_WIDTH], dtype=pl.INT32)
    with pl.spmd(64, name_hint="plan_gather_addresses", deps=[route_ready]) as gather_ready:
        mapping = _plan_gather_addresses(keys, table, ids, lengths, pool_ids, counts, placement, active, route, 4)
    ranges = pl.create_tensor([32, 32], dtype=pl.INT32)
    with pl.spmd(workers, name_hint="plan_sparse_panels", deps=[route_ready]) as ranges_ready:
        panels = _plan_panels(counts, pool_ids, ids, table, ranges, active, route, 4)
    ring_keys = pl.create_tensor([32 * 2 * _REINDEX_PANEL_BLOCKS, 512], dtype=pl.UINT8)
    ring_scales = pl.create_tensor([32 * 2 * _REINDEX_PANEL_BLOCKS, 32], dtype=pl.FP8E8M0)
    ranks = pl.create_tensor([tokens, _REINDEX_POOL_ROWS], dtype=pl.UINT16)
    with pl.spmd(workers, name_hint="sparse_gather_score_topk", sync_start=True,
                 deps=[route_ready, gather_ready, ranges_ready]):
        selected = _preplanned_score_group(query, query_scale, weights, keys, scales, table, ids, lengths,
                                           pool_ids, counts, ranks, mapping, ring_keys, ring_scales, panels,
                                           active, route, 4, packed_target, False)
    return selected


@pl.jit.inline(auto_scope=False)
def _score_generic_layout(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, keys: pl.Tensor, scales: pl.Tensor,
    table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor, output: pl.Tensor,
    pool_ids: pl.Tensor, counts: pl.Tensor, active: pl.Scalar[pl.INT32],
):
    tokens = pl.tensor.dim(query, 0)
    cache_pages = pl.tensor.dim(keys, 0)
    page_rows = pl.tensor.dim(keys, 1)
    cache_blocks = cache_pages * page_rows // 8
    packed_keys = pl.reshape(keys, [cache_blocks, 8 * INDEX_DIM // 2])
    packed_scales = pl.reshape(scales, [cache_blocks, 8 * INDEX_DIM // INDEX_CACHE_GROUP])
    target = pl.reshape(output, [tokens, 512])
    placement = pl.create_tensor([tokens, _PLAN_WIDTH], dtype=pl.INT32)
    with pl.spmd(64, name_hint="plan_reindex_layout") as gather_ready:
        mapping = _plan_generic_gather_addresses(table, ids, lengths, pool_ids, counts, placement,
                                                 cache_pages, page_rows, active)
    ranges = pl.create_tensor([32, 32], dtype=pl.INT32)
    route = pl.create_tensor([1, 16], dtype=pl.INT32)
    workers = pl.min(32, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="plan_reindex_layout_panels") as ranges_ready:
        panels = _plan_panels(counts, pool_ids, ids, table, ranges, active, route, 0)
    ring_keys = pl.create_tensor([32 * 2 * _REINDEX_PANEL_BLOCKS, 512], dtype=pl.UINT8)
    ring_scales = pl.create_tensor([32 * 2 * _REINDEX_PANEL_BLOCKS, 32], dtype=pl.FP8E8M0)
    ranks = pl.create_tensor([tokens, _REINDEX_POOL_ROWS], dtype=pl.UINT16)
    with pl.spmd(workers, name_hint="reindex_layout_score_topk", sync_start=True,
                 deps=[gather_ready, ranges_ready]):
        _preplanned_score_group(query, query_scale, weights, packed_keys, packed_scales, table, ids, lengths,
                                pool_ids, counts, ranks, mapping, ring_keys, ring_scales, panels,
                                active, route, 0, target, True)


@pl.jit.inline(auto_scope=False)
def score_single_mix_auto(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor,
    keys: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    scales: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    ids: pl.Tensor, lengths: pl.Tensor, output: pl.Tensor,
    pool_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    counts: pl.Tensor, active: pl.Scalar[pl.INT32],
):
    """Score a compact pool of up to 2,048 eight-row blocks per query."""
    pages = pl.tensor.dim(table, 1)
    capacity = pl.tensor.dim(pool_ids, 1)
    cache_pages = pl.tensor.dim(keys, 0)
    page_rows = pl.tensor.dim(keys, 1)
    has_candidates = cache_pages > 0 and pages > 0 and 0 < capacity and capacity <= CANDIDATE_TOPK_BLOCKS
    if has_candidates and page_rows == 128 and pages <= 16384:
        # The model may supply rank or layer slices of the index tensors.
        packed_keys: pl.Tensor[[cache_pages, 128, 1, INDEX_DIM // 2], pl.UINT8] = pl.reshape(
            keys, [cache_pages, 128, 1, INDEX_DIM // 2],
        )
        packed_scales: pl.Tensor[[cache_pages, 128, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0] = pl.reshape(
            scales, [cache_pages, 128, 1, INDEX_DIM // INDEX_CACHE_GROUP],
        )
        table_rows = pl.tensor.dim(table, 0)
        pool_rows = pl.tensor.dim(pool_ids, 0)
        page_table: pl.Tensor[[table_rows, pages], pl.INT32] = copy_index_metadata(table)
        candidate_pool: pl.Tensor[[pool_rows, capacity], pl.INT32] = copy_index_metadata(pool_ids)
        kinds = _prepare_single_mix_route(packed_keys, page_table, ids, lengths, candidate_pool, counts, active)
        modes = pl.create_tensor([1, 16], dtype=pl.INT32)
        short = pl.cast(pages <= 128, pl.INT32)
        with pl.spmd(1, name_hint="detect_reindex_batch") as route_ready:
            route = _reduce_reindex_route(kinds, modes, active, short)
        if pages <= 128:
            _score_short_routes(query, query_scale, weights, packed_keys, packed_scales, page_table, ids, lengths,
                                output, candidate_pool, counts, active, route, kinds, route_ready)
        else:
            _score_long_routes(query, query_scale, weights, packed_keys, packed_scales, page_table, ids, lengths,
                               output, candidate_pool, counts, active, route, route_ready)
    elif has_candidates and page_rows >= 8 and page_rows % 8 == 0:
        page_table = copy_index_metadata(table)
        candidate_pool = copy_index_metadata(pool_ids)
        _score_generic_layout(query, query_scale, weights, keys, scales, page_table, ids, lengths, output,
                              candidate_pool, counts, active)
    else:
        empty_target = pl.reshape(output, [pl.tensor.dim(output, 0), 512])
        with pl.spmd(64, name_hint="empty_reindex_topk"):
            empty = pl.tile.full([1, 512], dtype=pl.INT32, value=-1)
            for token in pl.range(pl.tile.get_block_idx(), active, pl.tile.get_block_num()):
                pl.store(empty, [token, 0], empty_target)
            pl.system.fence()
    return output


@pl.jit.inline(auto_scope=False)
def score_select_reindex(
    query: pl.Tensor[[T_DYN, INDEX_H * INDEX_DIM // 2], pl.UINT8],
    query_scale: pl.Tensor[[T_DYN, INDEX_H * _SCALE_COUNT], pl.FP8E8M0],
    weights: pl.Tensor[[T_DYN, INDEX_H], pl.BF16],
    index_cache: pl.Tensor,
    index_cache_scale: pl.Tensor,
    block_table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    scores: pl.Tensor[[T_DYN, INDEX_POOL_POSITIONS_DYN], pl.FP32],
    output: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Score an explicit candidate pool. The legacy scores buffer is unused."""
    return score_reindex(
        query, query_scale, weights, index_cache, index_cache_scale, block_table,
        request_ids, lengths, output, pool_block_ids, pool_block_counts, num_tokens,
    )


@pl.jit.inline(auto_scope=False)
def score_reindex(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, keys: pl.Tensor, scales: pl.Tensor,
    table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor, output: pl.Tensor,
    pool_ids: pl.Tensor, counts: pl.Tensor, active: pl.Scalar[pl.INT32],
):
    page_rows = pl.tensor.dim(keys, 1)
    if (pl.tensor.dim(pool_ids, 1) > CANDIDATE_TOPK_BLOCKS and pl.tensor.dim(table, 1) > 0
            and pl.tensor.dim(keys, 0) > 0 and (page_rows == 64 or page_rows == 128)):
        _score_wide_reindex(query, query_scale, weights, keys, scales, table, ids, lengths, output,
                            pool_ids, counts, active)
    else:
        score_single_mix_auto(query, query_scale, weights, keys, scales, table, ids, lengths, output,
                              pool_ids, counts, active)
    return output


@pl.jit.inline(auto_scope=False)
def _plan_score_runs(
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    runs: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    width: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="idx_score_plan_runs", deps=[ready]) as planned:
        run_count = pl.cast(0, pl.INT32)
        run_start = pl.cast(0, pl.INT32)
        previous_request = pl.cast(-1, pl.INT32)
        maximum_visible = pl.cast(0, pl.INT32)
        for token in pl.range(num_tokens):
            request = pl.read(request_ids, [token])
            if token > 0:
                if request != previous_request or token - run_start == SCORE_RUN_TILE:
                    pl.write(runs, [0, run_count], run_start)
                    pl.write(runs, [1, run_count], pl.cast(token, pl.INT32))
                    pl.write(runs, [2, run_count], maximum_visible)
                    run_count = run_count + pl.cast(1, pl.INT32)
                    run_start = pl.cast(token, pl.INT32)
                    maximum_visible = pl.cast(0, pl.INT32)
            visible = pl.cast(
                pl.max(0, pl.min(pl.read(lengths, [token]), width)),
                pl.INT32,
            )
            maximum_visible = pl.max(maximum_visible, visible)
            pl.write(runs, [3, token + 1], run_count)
            previous_request = request
        if num_tokens > 0:
            pl.write(runs, [0, run_count], run_start)
            pl.write(runs, [1, run_count], num_tokens)
            pl.write(runs, [2, run_count], maximum_visible)
            run_count = run_count + pl.cast(1, pl.INT32)
        pl.write(runs, [3, 0], run_count)
    return planned

@pl.jit.inline(auto_scope=False)
def _score_index_rows(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    cache: pl.Tensor,
    cache_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    scores: pl.Tensor,
    physical: pl.Tensor,
    runs: pl.Tensor,
    runs_ready: pl.Scalar[pl.TASK_ID],
    num_tokens: pl.Scalar[pl.INT32],
    cache_ready: pl.Scalar[pl.TASK_ID],
    query_ready: pl.Scalar[pl.TASK_ID],
    weights_ready: pl.Scalar[pl.TASK_ID],
):
    tokens = pl.tensor.dim(query, 0)
    query_rows = tokens * INDEX_H
    query_packed = pl.reshape(query, [query_rows, INDEX_DIM // 2])
    query_carrier = pl.create_tensor([query_rows, INDEX_DIM], dtype=pl.FP8E4M3FN)
    with pl.spmd(16, name_hint="idx_score_query_decode", deps=[query_ready]) as query_tid:
        worker = pl.tile.get_block_idx()
        for token in pl.range(worker, num_tokens, 16):
            packed_query = pl.tile.load(query_packed, [token * INDEX_H, 0], [INDEX_H, INDEX_DIM // 2], target_memory=pl.MemorySpace.Vec)
            source = pl.reshape(packed_query, [32 * 64])
            decoded = pl.tile.full([32 * 128], dtype=pl.UINT8, value=0)
            decoded = pl.tile.move(decoded, target_memory=pl.MemorySpace.Vec)
            with pl.reg_scope():
                for query_row in pl.hardware_loop(32):
                    r1_mask = pl.reg.full_mask(lanes=64)
                    r1_raw = pl.reg.load(source, query_row * 64, lanes=64)
                    r1_wide16 = pl.reg.convert(r1_raw, dtype=pl.UINT16)
                    r1_wide = pl.reg.convert(r1_wide16, dtype=pl.UINT32)
                    r1_nibble_mask = pl.reg.broadcast(15, lanes=64, dtype=pl.UINT32)
                    r1_low = pl.reg.bitwise_and(r1_wide, r1_nibble_mask)
                    r1_high = pl.reg.shift_rights(r1_wide, 4, r1_mask)
                    r1_high = pl.reg.bitwise_and(r1_high, r1_nibble_mask)
                    r1_magnitude_mask = pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32)
                    r1_sign_mask = pl.reg.broadcast(8, lanes=64, dtype=pl.UINT32)
                    r1_zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
                    r1_half = pl.reg.broadcast(48, lanes=64, dtype=pl.UINT32)
                    r1_low_magnitude = pl.reg.bitwise_and(r1_low, r1_magnitude_mask)
                    r1_low_bits = pl.reg.shift_lefts(r1_low_magnitude, 2, r1_mask)
                    r1_low_bits = pl.reg.adds(r1_low_bits, 48, r1_mask)
                    r1_low_zero = pl.reg.compares(r1_low_magnitude, 0, r1_mask, predicate="eq")
                    r1_low_half = pl.reg.compares(r1_low_magnitude, 1, r1_mask, predicate="eq")
                    r1_low_bits = pl.reg.select(r1_low_half, r1_half, r1_low_bits)
                    r1_low_bits = pl.reg.select(r1_low_zero, r1_zero, r1_low_bits)
                    r1_low_sign = pl.reg.bitwise_and(r1_low, r1_sign_mask)
                    r1_low_sign = pl.reg.shift_lefts(r1_low_sign, 4, r1_mask)
                    r1_low_bits = pl.reg.bitwise_or(r1_low_bits, r1_low_sign)
                    r1_low_signed = pl.reg.interpret_cast(r1_low_bits, dtype=pl.INT32)
                    r1_low_byte = pl.reg.convert(r1_low_signed, dtype=pl.INT8, saturate=False)
                    r1_low_byte = pl.reg.interpret_cast(r1_low_byte, dtype=pl.UINT8)
                    r1_high_magnitude = pl.reg.bitwise_and(r1_high, r1_magnitude_mask)
                    r1_high_bits = pl.reg.shift_lefts(r1_high_magnitude, 2, r1_mask)
                    r1_high_bits = pl.reg.adds(r1_high_bits, 48, r1_mask)
                    r1_high_zero = pl.reg.compares(r1_high_magnitude, 0, r1_mask, predicate="eq")
                    r1_high_half = pl.reg.compares(r1_high_magnitude, 1, r1_mask, predicate="eq")
                    r1_high_bits = pl.reg.select(r1_high_half, r1_half, r1_high_bits)
                    r1_high_bits = pl.reg.select(r1_high_zero, r1_zero, r1_high_bits)
                    r1_high_sign = pl.reg.bitwise_and(r1_high, r1_sign_mask)
                    r1_high_sign = pl.reg.shift_lefts(r1_high_sign, 4, r1_mask)
                    r1_high_bits = pl.reg.bitwise_or(r1_high_bits, r1_high_sign)
                    r1_high_signed = pl.reg.interpret_cast(r1_high_bits, dtype=pl.INT32)
                    r1_high_byte = pl.reg.convert(r1_high_signed, dtype=pl.INT8, saturate=False)
                    r1_high_byte = pl.reg.interpret_cast(r1_high_byte, dtype=pl.UINT8)
                    r1_first, r1_second = pl.reg.intlv(r1_low_byte, r1_high_byte, r1_mask)
                    _query_write0 = pl.reg.store(decoded, query_row * 128, r1_first)
                    _query_write1 = pl.reg.store(decoded, query_row * 128 + 64, r1_second)
            signed_carrier = pl.reinterpret_view(decoded, pl.INT8)
            carrier = pl.reinterpret_view(signed_carrier, pl.FP8E4M3FN)
            decoded_query = pl.reshape(carrier, [32, INDEX_DIM])
            query_carrier = pl.store(decoded_query, [token * INDEX_H, 0], query_carrier)

    pages = pl.tensor.dim(cache, 0)
    cache_rows = pages * 128
    packed_cache = pl.reshape(cache, [cache_rows, INDEX_DIM // 2])
    decoded_keys = pl.create_tensor([cache_rows, INDEX_DIM], dtype=pl.FP8E4M3FN)
    with pl.spmd(16, name_hint="idx_score_key_decode", deps=[cache_ready]) as cache_tid:
        worker = pl.tile.get_block_idx()
        for page in pl.range(worker, pages, 16):
            packed_key = pl.tile.load(packed_cache, [page * 128, 0], [128, INDEX_DIM // 2], target_memory=pl.MemorySpace.Vec)
            key_source = pl.reshape(packed_key, [128 * 64])
            key_decoded = pl.tile.full([128 * 128], dtype=pl.UINT8, value=0)
            key_decoded = pl.tile.move(key_decoded, target_memory=pl.MemorySpace.Vec)
            with pl.reg_scope():
                for key_row in pl.hardware_loop(128):
                    r2_key_mask = pl.reg.full_mask(lanes=64)
                    r2_key_raw = pl.reg.load(key_source, key_row * 64, lanes=64)
                    r2_key_wide16 = pl.reg.convert(r2_key_raw, dtype=pl.UINT16)
                    r2_key_wide = pl.reg.convert(r2_key_wide16, dtype=pl.UINT32)
                    r2_key_nibble_mask = pl.reg.broadcast(15, lanes=64, dtype=pl.UINT32)
                    r2_key_low = pl.reg.bitwise_and(r2_key_wide, r2_key_nibble_mask)
                    r2_key_high = pl.reg.shift_rights(r2_key_wide, 4, r2_key_mask)
                    r2_key_high = pl.reg.bitwise_and(r2_key_high, r2_key_nibble_mask)
                    r2_key_magnitude_mask = pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32)
                    r2_key_sign_mask = pl.reg.broadcast(8, lanes=64, dtype=pl.UINT32)
                    r2_key_zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
                    r2_key_half = pl.reg.broadcast(48, lanes=64, dtype=pl.UINT32)
                    r2_key_low_magnitude = pl.reg.bitwise_and(r2_key_low, r2_key_magnitude_mask)
                    r2_key_low_bits = pl.reg.shift_lefts(r2_key_low_magnitude, 2, r2_key_mask)
                    r2_key_low_bits = pl.reg.adds(r2_key_low_bits, 48, r2_key_mask)
                    r2_key_low_zero = pl.reg.compares(r2_key_low_magnitude, 0, r2_key_mask, predicate="eq")
                    r2_key_low_half = pl.reg.compares(r2_key_low_magnitude, 1, r2_key_mask, predicate="eq")
                    r2_key_low_bits = pl.reg.select(r2_key_low_half, r2_key_half, r2_key_low_bits)
                    r2_key_low_bits = pl.reg.select(r2_key_low_zero, r2_key_zero, r2_key_low_bits)
                    r2_key_low_sign = pl.reg.bitwise_and(r2_key_low, r2_key_sign_mask)
                    r2_key_low_sign = pl.reg.shift_lefts(r2_key_low_sign, 4, r2_key_mask)
                    r2_key_low_bits = pl.reg.bitwise_or(r2_key_low_bits, r2_key_low_sign)
                    r2_key_low_signed = pl.reg.interpret_cast(r2_key_low_bits, dtype=pl.INT32)
                    r2_key_low_byte = pl.reg.convert(r2_key_low_signed, dtype=pl.INT8, saturate=False)
                    r2_key_low_byte = pl.reg.interpret_cast(r2_key_low_byte, dtype=pl.UINT8)
                    r2_key_high_magnitude = pl.reg.bitwise_and(r2_key_high, r2_key_magnitude_mask)
                    r2_key_high_bits = pl.reg.shift_lefts(r2_key_high_magnitude, 2, r2_key_mask)
                    r2_key_high_bits = pl.reg.adds(r2_key_high_bits, 48, r2_key_mask)
                    r2_key_high_zero = pl.reg.compares(r2_key_high_magnitude, 0, r2_key_mask, predicate="eq")
                    r2_key_high_half = pl.reg.compares(r2_key_high_magnitude, 1, r2_key_mask, predicate="eq")
                    r2_key_high_bits = pl.reg.select(r2_key_high_half, r2_key_half, r2_key_high_bits)
                    r2_key_high_bits = pl.reg.select(r2_key_high_zero, r2_key_zero, r2_key_high_bits)
                    r2_key_high_sign = pl.reg.bitwise_and(r2_key_high, r2_key_sign_mask)
                    r2_key_high_sign = pl.reg.shift_lefts(r2_key_high_sign, 4, r2_key_mask)
                    r2_key_high_bits = pl.reg.bitwise_or(r2_key_high_bits, r2_key_high_sign)
                    r2_key_high_signed = pl.reg.interpret_cast(r2_key_high_bits, dtype=pl.INT32)
                    r2_key_high_byte = pl.reg.convert(r2_key_high_signed, dtype=pl.INT8, saturate=False)
                    r2_key_high_byte = pl.reg.interpret_cast(r2_key_high_byte, dtype=pl.UINT8)
                    r2_key_first, r2_key_second = pl.reg.intlv(r2_key_low_byte, r2_key_high_byte, r2_key_mask)
                    _key_write0 = pl.reg.store(key_decoded, key_row * 128, r2_key_first)
                    _key_write1 = pl.reg.store(key_decoded, key_row * 128 + 64, r2_key_second)
            key_signed_carrier = pl.reinterpret_view(key_decoded, pl.INT8)
            key_carrier = pl.reinterpret_view(key_signed_carrier, pl.FP8E4M3FN)
            key = pl.reshape(key_carrier, [128, INDEX_DIM])
            decoded_keys = pl.store(key, [page * 128, 0], decoded_keys)

    width = pl.tensor.dim(scores, 1)
    panels = (width + SCORE_TILE - 1) // SCORE_TILE
    table_width = pl.tensor.dim(table, 1)
    requests = pl.tensor.dim(table, 0)
    scale_rows = cache_rows // 8
    query_scale_width = tokens * INDEX_H * 4
    flat_scales = pl.reshape(cache_scale, [scale_rows, 32])
    flat_query_scales = pl.reshape(query_scale, [1, query_scale_width])
    run_count = pl.cast(
        pl.read(runs, [3, 0]),
        pl.INDEX,
    )
    workers = pl.max(1, pl.min(32, pl.system.available_cluster_count()))
    work_count = run_count * panels
    batch_capacity = pl.max(1, pl.min(work_count, workers * SCORE_BATCH_TILE))
    dot_rows = batch_capacity * SCORE_ROWS_TILE
    key_rows = batch_capacity * SCORE_TILE
    panel_slots = batch_capacity * 16
    dot_backing = pl.create_tensor([dot_rows, SCORE_TILE], dtype=pl.BF16)
    staged_keys = pl.create_tensor([key_rows, INDEX_DIM], dtype=pl.FP8E4M3FN)
    staged_scales = pl.create_tensor([batch_capacity, SCORE_TILE * 4], dtype=pl.UINT8)
    panel_valid = pl.create_tensor([panel_slots], dtype=pl.INT32)
    shards = workers
    if panels > 100:
        shards = pl.max(workers, (work_count + 99) // 100)
    owners = pl.min(shards, work_count)
    previous_batch = runs_ready
    batch_limit = pl.max(1, work_count)
    for batch_begin in pl.range(0, batch_limit, batch_capacity):
        batch_end = pl.min(work_count, batch_begin + batch_capacity)
        with pl.spmd(workers, name_hint="idx_score_gather_reg", deps=[cache_tid, previous_batch]) as gather_tid:
            worker = pl.tile.get_block_idx()
            for work in pl.range(batch_begin + worker, batch_end, workers):
                staging_slot = work - batch_begin
                run_id = work // panels
                begin = (work % panels) * SCORE_TILE
                first_token = pl.cast(
                    pl.read(runs, [0, run_id]),
                    pl.INDEX,
                )
                end_token = pl.cast(
                    pl.read(runs, [1, run_id]),
                    pl.INDEX,
                )
                maximum = pl.cast(
                    pl.read(runs, [2, run_id]),
                    pl.INDEX,
                )
                request = pl.read(request_ids, [first_token])
                keys = pl.tile.full([SCORE_TILE, INDEX_DIM], dtype=pl.INT8, value=0)
                scale_bytes = pl.tile.full([1, SCORE_TILE * 4], dtype=pl.INT8, value=127)
                mapping = pl.tile.full([SCORE_TILE], dtype=pl.INT32, value=-1)
                mapping = pl.tile.move(mapping, target_memory=pl.MemorySpace.Vec)
                have_dot = pl.cast(0, pl.INT32)
                for piece in pl.range(2):
                    logical = begin + piece * 128
                    if logical < maximum and request >= 0 and request < requests:
                        logical_page = logical // 128
                        if logical_page < table_width:
                            page_id = pl.read(table, [pl.cast(request, pl.INDEX), logical_page])
                            if page_id >= 0 and page_id < pages:
                                row = pl.cast(page_id, pl.INDEX) * 128
                                raw_page = pl.tile.load(decoded_keys, [row, 0], [128, INDEX_DIM], target_memory=pl.MemorySpace.Vec)
                                keys = pl.tile.assemble(keys, pl.reinterpret_view(raw_page, pl.INT8), [piece * 128, 0])
                                raw_page_scale = pl.tile.load(flat_scales, [row // 8, 0], [16, 32], target_memory=pl.MemorySpace.Vec)
                                page_scale_bytes = pl.reinterpret_view(pl.reinterpret_view(raw_page_scale, pl.UINT8), pl.INT8)
                                page_scale_row = pl.reshape(page_scale_bytes, [1, 512])
                                scale_bytes = pl.tile.assemble(scale_bytes, page_scale_row, [0, piece * 512])
                                page_row_i32 = pl.cast(row, pl.INT32)
                                page_mapping_base = pl.cast(piece * 128, pl.UINT32)
                                with pl.reg_scope():
                                    page_mask = pl.reg.full_mask(lanes=64)
                                    for page_half in pl.hardware_loop(2):
                                        page_rows = pl.reg.index_gen(page_row_i32, lanes=64, dtype=pl.INT32)
                                        page_rows = pl.reg.adds(page_rows, pl.cast(page_half * 64, pl.INT32), page_mask)
                                        page_addresses = pl.reg.index_gen(page_mapping_base, lanes=64, dtype=pl.UINT32)
                                        page_addresses = pl.reg.adds(page_addresses, pl.cast(page_half * 64, pl.UINT32), page_mask)
                                        _page_mapping_write = pl.reg.scatter(mapping, page_addresses, page_rows, page_mask)
                                have_dot = pl.cast(1, pl.INT32)
                staged_keys = pl.store(pl.reinterpret_view(keys, pl.FP8E4M3FN), [staging_slot * SCORE_TILE, 0], staged_keys)
                staged_scales = pl.store(pl.reinterpret_view(scale_bytes, pl.UINT8), [staging_slot, 0], staged_scales)
                pl.write(panel_valid, [staging_slot * 16], have_dot)
                for token in pl.range(first_token, end_token):
                    token_mapping = mapping
                    token_mapping = pl.tile.full([SCORE_TILE], dtype=pl.INT32, value=-1)
                    token_mapping = pl.tile.move(token_mapping, target_memory=pl.MemorySpace.Vec)
                    visible_i32 = pl.cast(
                        pl.max(0, pl.read(lengths, [token])),
                        pl.INT32,
                    )
                    logical_i32 = pl.cast(begin, pl.INT32)
                    with pl.reg_scope():
                        token_mask = pl.reg.full_mask(lanes=64)
                        token_invalid = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                        for token_part in pl.hardware_loop(SCORE_TILE // 64):
                            token_ids = pl.reg.load(mapping, token_part * 64, lanes=64)
                            token_logical = pl.reg.index_gen(logical_i32, lanes=64, dtype=pl.INT32)
                            token_logical = pl.reg.adds(token_logical, pl.cast(token_part * 64, pl.INT32), token_mask)
                            token_visible = pl.reg.compares(token_logical, visible_i32, token_mask, predicate="lt")
                            token_ids = pl.reg.select(token_visible, token_ids, token_invalid)
                            _token_mapping_write = pl.reg.store(token_mapping, token_part * 64, token_ids)
                    mapping_row = pl.reshape(token_mapping, [1, SCORE_TILE])
                    active = pl.min(SCORE_TILE, width - begin)
                    physical = pl.store(pl.set_validshape(mapping_row, 1, active), [token, begin], physical)

        with pl.spmd(workers, name_hint="idx_score_dot", deps=[gather_tid, query_tid], optimizations=[pl.cross_core_slot(slot_num=1)]) as dot_tid:
            worker = pl.tile.get_block_idx()
            for shard in pl.range(worker, owners, workers):
                first_work = pl.max(batch_begin, work_count * shard // owners)
                end_work = pl.min(batch_end, work_count * (shard + 1) // owners)
                if first_work < end_work:
                    first_run = first_work // panels
                    end_run = (end_work + panels - 1) // panels
                    for run_id in pl.range(first_run, end_run):
                        first_panel = pl.max(0, first_work - run_id * panels)
                        end_panel = pl.min(panels, end_work - run_id * panels)
                        first_token = pl.cast(
                            pl.read(runs, [0, run_id]),
                            pl.INDEX,
                        )
                        end_token = pl.cast(
                            pl.read(runs, [1, run_id]),
                            pl.INDEX,
                        )
                        valid_query_rows = (end_token - first_token) * INDEX_H
                        raw_query = pl.tile.load(
                            query_carrier, [first_token * INDEX_H, 0],
                            [SCORE_ROWS_TILE, INDEX_DIM], valid_shape=[valid_query_rows, INDEX_DIM],
                            target_memory=pl.MemorySpace.Vec,
                        )
                        padded_query = pl.fillpad(raw_query, pad_value=pl.PadValue.zero)
                        query_tile = pl.set_validshape(padded_query, SCORE_ROWS_TILE, INDEX_DIM)
                        valid_query_scales = (end_token - first_token) * INDEX_H * 4
                        raw_query_scale = pl.tile.load(
                            flat_query_scales, [0, first_token * INDEX_H * 4],
                            [1, SCORE_ROWS_TILE * 4], valid_shape=[1, valid_query_scales],
                            target_memory=pl.MemorySpace.Vec,
                        )
                        padded_query_scale = pl.fillpad(raw_query_scale, pad_value=pl.PadValue.zero)
                        full_query_scale = pl.set_validshape(padded_query_scale, 1, SCORE_ROWS_TILE * 4)
                        query_bytes = pl.reinterpret_view(full_query_scale, pl.UINT8)
                        query_temporary = pl.create_tile([1, 128], dtype=pl.UINT8)
                        query_zz = pl.tmov_x2zz(query_bytes, query_temporary, group_axis=1, dst_rows=SCORE_ROWS_TILE, dst_cols=4)
                        query_rows0 = pl.tile.slice(query_tile, [96, INDEX_DIM], [0, 0])
                        query_mat0 = pl.tile.move(
                            query_rows0, target_memory=pl.MemorySpace.Mat,
                            blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major,
                        )
                        query_left0 = pl.tile.move(query_mat0, target_memory=pl.MemorySpace.Left)
                        query_rows1 = pl.tile.slice(query_tile, [96, INDEX_DIM], [96, 0])
                        query_mat1 = pl.tile.move(
                            query_rows1, target_memory=pl.MemorySpace.Mat,
                            blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major,
                        )
                        query_left1 = pl.tile.move(query_mat1, target_memory=pl.MemorySpace.Left)
                        for panel in pl.range(first_panel, end_panel):
                            work = run_id * panels + panel
                            staging_slot = work - batch_begin
                            if pl.read(panel_valid, [staging_slot * 16]) != 0:
                                dot_keys = pl.tile.load(
                                    staged_keys, [staging_slot * SCORE_TILE, 0],
                                    [SCORE_TILE, INDEX_DIM],
                                    target_memory=pl.MemorySpace.Vec,
                                )
                                dot_scale_bytes = pl.tile.load(staged_scales, [staging_slot, 0], [1, SCORE_TILE * 4], target_memory=pl.MemorySpace.Vec)
                                scale_temporary = pl.create_tile([1, 128], dtype=pl.UINT8)
                                key_zz = pl.tmov_x2zz(dot_scale_bytes, scale_temporary, group_axis=1, dst_rows=SCORE_TILE, dst_cols=4)
                                key_scale_nn = pl.tile.transpose_view(pl.reinterpret_view(key_zz, pl.FP8E8M0))
                                keys_i8 = pl.reinterpret_view(dot_keys, pl.INT8)
                                keys_kn_i8 = pl.tile.transpose(keys_i8, 0, 1)
                                keys_kn = pl.reinterpret_view(keys_kn_i8, pl.FP8E4M3FN)
                                keys_mat = pl.tile.move(
                                    keys_kn, target_memory=pl.MemorySpace.Mat,
                                    blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major,
                                )
                                keys_right = pl.tile.move(keys_mat, target_memory=pl.MemorySpace.Right)
                                key_scale_mat = pl.tile.move(
                                    key_scale_nn, target_memory=pl.MemorySpace.Mat,
                                    blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major,
                                )
                                key_right_scale = pl.tile.move(key_scale_mat, target_memory=pl.MemorySpace.RightScale)
                                query_scale0 = pl.tile.slice(pl.reinterpret_view(query_zz, pl.FP8E8M0), [96, 4], [0, 0])
                                query_scale_mat0 = pl.tile.move(
                                    query_scale0, target_memory=pl.MemorySpace.Mat,
                                    blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major,
                                )
                                query_left_scale0 = pl.tile.move(query_scale_mat0, target_memory=pl.MemorySpace.LeftScale)
                                dot0 = pl.matmul_mx(query_left0, query_left_scale0, keys_right, key_right_scale)
                                rounded_dot0 = pl.cast(dot0, pl.BF16, mode="rint")
                                dot_backing = pl.store(rounded_dot0, [staging_slot * SCORE_ROWS_TILE, 0], dot_backing)
                                query_scale1 = pl.tile.slice(pl.reinterpret_view(query_zz, pl.FP8E8M0), [96, 4], [96, 0])
                                query_scale_mat1 = pl.tile.move(
                                    query_scale1, target_memory=pl.MemorySpace.Mat,
                                    blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major,
                                )
                                query_left_scale1 = pl.tile.move(query_scale_mat1, target_memory=pl.MemorySpace.LeftScale)
                                dot1 = pl.matmul_mx(query_left1, query_left_scale1, keys_right, key_right_scale)
                                rounded_dot1 = pl.cast(dot1, pl.BF16, mode="rint")
                                dot_backing = pl.store(rounded_dot1, [staging_slot * SCORE_ROWS_TILE + 96, 0], dot_backing)

        with pl.spmd(workers, name_hint="idx_score_reduce", deps=[dot_tid, weights_ready]) as completed:
            worker = pl.tile.get_block_idx()
            for work in pl.range(batch_begin + worker, batch_end, workers):
                staging_slot = work - batch_begin
                run_id = work // panels
                begin = (work % panels) * SCORE_TILE
                first_token = pl.cast(
                    pl.read(runs, [0, run_id]),
                    pl.INDEX,
                )
                end_token = pl.cast(
                    pl.read(runs, [1, run_id]),
                    pl.INDEX,
                )
                for run_row in pl.range(end_token - first_token):
                    token = first_token + run_row
                    active = pl.min(SCORE_TILE, width - begin)
                    reduce_dot = pl.tile.full([INDEX_H, SCORE_TILE], dtype=pl.BF16, value=0.0)
                    if pl.read(panel_valid, [staging_slot * 16]) != 0:
                        reduce_dot = pl.tile.load(
                            dot_backing, [staging_slot * SCORE_ROWS_TILE + run_row * INDEX_H, 0],
                            [INDEX_H, SCORE_TILE],
                            target_memory=pl.MemorySpace.Vec,
                        )
                    weight_row = pl.tile.load(weights, [token, 0], [1, INDEX_H], target_memory=pl.MemorySpace.Vec)
                    weight_pad = pl.tile.full([1, 64], dtype=pl.BF16, value=0.0)
                    weight_pad = pl.tile.assemble(weight_pad, weight_row, [0, 0])
                    weight_vec = pl.reshape(pl.tile.move(weight_pad, target_memory=pl.MemorySpace.Vec), [64])
                    total = pl.tile.full([SCORE_TILE], dtype=pl.FP32, value=0.0)
                    total = pl.tile.move(total, target_memory=pl.MemorySpace.Vec)
                    reduce_dot = pl.reshape(reduce_dot, [INDEX_H * SCORE_TILE])
                    reduce_mapping = pl.tile.load(
                        physical, [token, begin],
                        [1, SCORE_TILE], valid_shape=[1, active],
                        target_memory=pl.MemorySpace.Vec,
                    )
                    reduce_mapping = pl.fillpad(reduce_mapping, pad_value=pl.PadValue.min)
                    mapping_vec = pl.reshape(pl.set_validshape(reduce_mapping, 1, SCORE_TILE), [SCORE_TILE])
                    with pl.reg_scope():
                        r0_mask64 = pl.reg.full_mask(lanes=64)
                        r0_mask = pl.reg.full_mask(lanes=128)
                        r0_raw_weights = pl.reg.load(weight_vec, lanes=64)
                        r0_weight_bits16 = pl.reg.interpret_cast(r0_raw_weights, dtype=pl.UINT16)
                        r0_weight_bits = pl.reg.convert(r0_weight_bits16, dtype=pl.UINT32)
                        r0_weight_bits = pl.reg.shift_lefts(r0_weight_bits, 16, r0_mask64)
                        r0_weight_values = pl.reg.interpret_cast(r0_weight_bits, dtype=pl.FP32)
                        r0_weight_values = pl.reg.muls(r0_weight_values, 0.015625, r0_mask64)
                        r0_scaled_bits = pl.reg.interpret_cast(r0_weight_values, dtype=pl.UINT32)
                        r0_high = pl.reg.shift_rights(r0_scaled_bits, 16, r0_mask64)
                        r0_one = pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32)
                        r0_lsb = pl.reg.bitwise_and(r0_high, r0_one)
                        r0_bias = pl.reg.broadcast(32767, lanes=64, dtype=pl.UINT32)
                        r0_rounded = pl.reg.add(pl.reg.add(r0_scaled_bits, r0_bias), r0_lsb)
                        r0_halfwords = pl.reg.interpret_cast(r0_rounded, dtype=pl.UINT16)
                        r0_even, r0_weights_bits = pl.reg.dintlv(r0_halfwords, r0_halfwords, r0_mask)
                        r0_zero = pl.reg.broadcast(0.0, lanes=128, dtype=pl.BF16)
                        for reduce_part in pl.hardware_loop(SCORE_TILE // 128):
                            r0_acc = r0_zero
                            for head in pl.unroll(INDEX_H):
                                r0_dots = pl.reg.load(reduce_dot, head * SCORE_TILE + reduce_part * 128, lanes=128)
                                r0_positive = pl.reg.maximum(r0_dots, r0_zero)
                                r0_indices = pl.reg.broadcast(pl.cast(head, pl.UINT16), lanes=128, dtype=pl.UINT16)
                                r0_repeated_bits = pl.reg.gather_lanes(r0_weights_bits, r0_indices)
                                r0_repeated = pl.reg.interpret_cast(r0_repeated_bits, dtype=pl.BF16)
                                r0_acc = pl.reg.mula(r0_acc, r0_positive, r0_repeated)
                            r0_acc = pl.reg.add(r0_acc, r0_zero)
                            r0_total_bits16 = pl.reg.interpret_cast(r0_acc, dtype=pl.UINT16)
                            r0_total_bits = pl.reg.convert(r0_total_bits16, dtype=pl.UINT32)
                            r0_total_bits = pl.reg.shift_lefts(r0_total_bits, 16, r0_mask)
                            r0_values = pl.reg.interpret_cast(r0_total_bits, dtype=pl.FP32)
                            r0_physical_ids = pl.reg.load(mapping_vec, reduce_part * 128, lanes=128)
                            r0_valid = pl.reg.compares(r0_physical_ids, 0, r0_mask, predicate="ge")
                            r0_invalid_bits = pl.reg.broadcast(-8388608, lanes=128, dtype=pl.INT32)
                            r0_invalid = pl.reg.interpret_cast(r0_invalid_bits, dtype=pl.FP32)
                            r0_values = pl.reg.select(r0_valid, r0_values, r0_invalid)
                            _score_write = pl.reg.store(total, reduce_part * 128, r0_values)
                    total_row = pl.reshape(total, [1, SCORE_TILE])
                    scores = pl.store(pl.set_validshape(total_row, 1, active), [token, begin], scores)
        previous_batch = completed
    return previous_batch

@pl.jit.inline(auto_scope=False)
def _select_index_topk_sharded(
    scores: pl.Tensor,
    physical: pl.Tensor,
    lengths: pl.Tensor,
    runs: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    shards: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    short_history_policy: pl.constexpr,
    packed_bf16: pl.constexpr,
):
    width = pl.tensor.dim(scores, 1)
    capacity = pl.tensor.dim(scores, 0)
    workers = pl.max(1, pl.min(32, pl.system.available_cluster_count()))
    panels = pl.cast((width + 255) // 256, pl.INT32)
    candidate_width = shards * INDEX_TOPK
    candidate_keys = pl.create_tensor([capacity, candidate_width], dtype=pl.UINT16)
    candidate_ids = pl.create_tensor([capacity, candidate_width], dtype=pl.INT32)
    with pl.spmd(workers, name_hint="idx_topk_shards_reg", deps=[ready]) as local_done:
        worker = pl.tile.get_block_idx()
        total = pl.cast(pl.read(runs, [3, 0]) * panels, pl.INT32)
        owners = pl.cast(pl.min(shards, total), pl.INT32)
        for shard in pl.range(worker, shards, workers):
            empty_keys = pl.tile.full([1, INDEX_TOPK], dtype=pl.UINT16, value=0)
            empty_ids = pl.tile.full([1, INDEX_TOPK], dtype=pl.INT32, value=-1)
            for clear_token in pl.range(num_tokens):
                candidate_keys = pl.store(empty_keys, [clear_token, shard * INDEX_TOPK], candidate_keys)
                candidate_ids = pl.store(empty_ids, [clear_token, shard * INDEX_TOPK], candidate_ids)
            if shard < owners:
                first = pl.cast(total * shard // owners, pl.INT32)
                finish = pl.cast(total * (shard + 1) // owners, pl.INT32)
                first_run = first // panels
                last_run = (finish - 1) // panels
                for run_id in pl.range(first_run, last_run + 1):
                    first_panel = pl.max(first, run_id * panels) - run_id * panels
                    last_panel = pl.min(finish, (run_id + 1) * panels) - run_id * panels
                    logical_begin = pl.cast(first_panel * 256, pl.INT32)
                    local_width = pl.cast(
                        pl.min((last_panel - first_panel) * 256, width - logical_begin),
                        pl.INT32,
                    )
                    run_begin = pl.cast(
                        pl.read(runs, [0, run_id]),
                        pl.INT32,
                    )
                    run_end = pl.cast(
                        pl.read(runs, [1, run_id]),
                        pl.INT32,
                    )
                    for token in pl.range(run_begin, run_end):
                        compute_local = pl.cast(1, pl.INT32)
                        if short_history_policy == "all_if_fits":
                            if pl.read(lengths, [token]) <= INDEX_TOPK:
                                compute_local = pl.cast(0, pl.INT32)
                        if compute_local == 1:
                            cache_raw = pl.tile.load(
                                scores, [token, logical_begin],
                                [1, SCORE_SHARD_CACHE], valid_shape=[1, pl.cast(local_width, pl.INDEX)],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            cache_pad = pl.fillpad(cache_raw, pad_value=pl.PadValue.min)
                            cache_full = pl.set_validshape(cache_pad, 1, SCORE_SHARD_CACHE)
                            cache_values = pl.reshape(cache_full, [SCORE_SHARD_CACHE])
                            cached_keys = pl.tile.full([SCORE_SHARD_CACHE], dtype=pl.UINT16, value=127)
                            cached_keys = pl.tile.move(cached_keys, target_memory=pl.MemorySpace.Vec)
                            cached_high = pl.tile.full([256], dtype=pl.UINT16, value=0)
                            cached_high = pl.tile.move(cached_high, target_memory=pl.MemorySpace.Vec)
                            cache_segments = pl.cast((local_width + 63) // 64, pl.INT32)
                            cache_pack = pl.tile.full([128], dtype=pl.UINT16, value=0)
                            cache_pack = pl.tile.move(cache_pack, target_memory=pl.MemorySpace.Vec)
                            with pl.reg_scope():
                                cache_mask = pl.reg.full_mask(lanes=64)
                                cache_pack_mask = pl.reg.full_mask(lanes=128)
                                cache_sign = pl.reg.broadcast(32768, lanes=64, dtype=pl.UINT32)
                                cache_word = pl.reg.broadcast(65535, lanes=64, dtype=pl.UINT32)
                                cache_invalid = pl.reg.broadcast(127, lanes=64, dtype=pl.UINT32)
                                for cache_segment in pl.hardware_loop(cache_segments):
                                    if packed_bf16:
                                        raw_bf16 = pl.reg.load(cache_values, cache_segment * 64, lanes=64)
                                        cache_bf16 = pl.reg.convert(raw_bf16, dtype=pl.UINT32)
                                    else:
                                        cache_input = pl.reg.load(cache_values, cache_segment * 64, lanes=64)
                                        cache_bits = pl.reg.interpret_cast(cache_input, dtype=pl.UINT32)
                                        cache_bf16 = pl.reg.shift_rights(cache_bits, 16, cache_mask)
                                    cache_negative = pl.reg.compares(cache_bf16, 32768, cache_mask, predicate="ge")
                                    cache_negative_key = pl.reg.bitwise_and(pl.reg.bitwise_not(cache_bf16), cache_word)
                                    cache_positive_key = pl.reg.bitwise_xor(cache_bf16, cache_sign)
                                    cache_key32 = pl.reg.select(cache_negative, cache_negative_key, cache_positive_key)
                                    cache_positions = pl.reg.index_gen(pl.cast(cache_segment * 64, pl.INT32), lanes=64, dtype=pl.INT32)
                                    cache_active = pl.reg.compares(cache_positions, local_width, cache_mask, predicate="lt")
                                    cache_key32 = pl.reg.select(cache_active, cache_key32, cache_invalid)
                                    cache_key_halves = pl.reg.interpret_cast(cache_key32, dtype=pl.UINT16)
                                    cache_key_even, cache_key_odd = pl.reg.dintlv(cache_key_halves, cache_key_halves, cache_pack_mask)
                                    _cache_pack_write = pl.reg.store(cache_pack, value=cache_key_even)
                                    cache_key16 = pl.reg.load(cache_pack, lanes=64)
                                    _cache_key_write = pl.reg.store(cached_keys, cache_segment * 64, cache_key16)
                                    cache_high32 = pl.reg.shift_rights(cache_key32, 8, cache_mask)
                                    cache_high_i32 = pl.reg.interpret_cast(cache_high32, dtype=pl.INT32)
                                    cache_high_i8 = pl.reg.convert(cache_high_i32, dtype=pl.INT8, saturate=False)
                                    cache_high_bytes = pl.reg.interpret_cast(cache_high_i8, dtype=pl.UINT8)
                                    cache_hist_previous = pl.reg.load(cached_high, lanes=256)
                                    cache_hist_next = pl.reg.chist(cache_hist_previous, cache_high_bytes, cache_active)
                                    _cache_hist_write = pl.reg.store(cached_high, value=cache_hist_next)
                            local_cutoff = pl.cast(127, pl.INT32)
                            local_ties = pl.cast(INDEX_TOPK, pl.INT32)
                            if local_width > INDEX_TOPK:
                                local_rank = pl.cast(local_width - INDEX_TOPK + 1, pl.INT32)
                                local_cutoff = pl.cast(0, pl.INT32)
                                local_high_search_lower = pl.cast(0, pl.INT32)
                                local_high_search_upper = pl.cast(255, pl.INT32)
                                for local_high_search_step in pl.range(8):
                                    local_high_search_middle = pl.cast((local_high_search_lower + local_high_search_upper) // 2, pl.INT32)
                                    local_high_search_cumulative = pl.cast(
                                        pl.tile.read(cached_high, [pl.cast(local_high_search_middle, pl.INDEX)]),
                                        pl.INT32,
                                    )
                                    if local_high_search_cumulative >= local_rank:
                                        local_high_search_upper = local_high_search_middle
                                    else:
                                        local_high_search_lower = pl.cast(local_high_search_middle + 1, pl.INT32)
                                local_high_search_previous = pl.cast(0, pl.INT32)
                                if local_high_search_lower > 0:
                                    local_high_search_previous = pl.cast(
                                        pl.tile.read(cached_high, [pl.cast(local_high_search_lower - 1, pl.INDEX)]),
                                        pl.INT32,
                                    )
                                _local_high_search_bin_count = pl.cast(pl.tile.read(cached_high, [pl.cast(local_high_search_lower, pl.INDEX)]), pl.INT32) - local_high_search_previous
                                local_rank = pl.cast(local_rank - local_high_search_previous, pl.INT32)
                                local_cutoff = pl.cast(local_cutoff + local_high_search_lower * 256, pl.INT32)
                                local_low_hist = pl.tile.full([256], dtype=pl.UINT16, value=0)
                                local_low_hist = pl.tile.move(local_low_hist, target_memory=pl.MemorySpace.Vec)
                                local_low_segments = pl.cast((local_width + 63) // 64, pl.INT32)
                                local_low_high = pl.cast(local_cutoff // 256, pl.UINT32)
                                with pl.reg_scope():
                                    local_low_mask = pl.reg.full_mask(lanes=64)
                                    local_low_byte_mask = pl.reg.broadcast(255, lanes=64, dtype=pl.UINT32)
                                    for local_low_segment in pl.hardware_loop(local_low_segments):
                                        local_low_keys16 = pl.reg.load(cached_keys, local_low_segment * 64, lanes=64)
                                        local_low_keys32 = pl.reg.convert(local_low_keys16, dtype=pl.UINT32)
                                        local_low_upper = pl.reg.shift_rights(local_low_keys32, 8, local_low_mask)
                                        local_low_lower = pl.reg.bitwise_and(local_low_keys32, local_low_byte_mask)
                                        local_low_signed = pl.reg.interpret_cast(local_low_lower, dtype=pl.INT32)
                                        local_low_bytes_i8 = pl.reg.convert(local_low_signed, dtype=pl.INT8, saturate=False)
                                        local_low_bytes = pl.reg.interpret_cast(local_low_bytes_i8, dtype=pl.UINT8)
                                        local_low_positions = pl.reg.index_gen(pl.cast(local_low_segment * 64, pl.INT32), lanes=64, dtype=pl.INT32)
                                        local_low_active = pl.reg.compares(local_low_positions, local_width, local_low_mask, predicate="lt")
                                        local_low_matching = pl.reg.compares(local_low_upper, local_low_high, local_low_mask, predicate="eq")
                                        local_low_selected = pl.reg.mask_and(local_low_active, local_low_matching)
                                        local_low_prior = pl.reg.load(local_low_hist, lanes=256)
                                        local_low_next = pl.reg.chist(local_low_prior, local_low_bytes, local_low_selected)
                                        _local_low_hist_write = pl.reg.store(local_low_hist, value=local_low_next)
                                local_low_search_lower = pl.cast(0, pl.INT32)
                                local_low_search_upper = pl.cast(255, pl.INT32)
                                for local_low_search_step in pl.range(8):
                                    local_low_search_middle = pl.cast((local_low_search_lower + local_low_search_upper) // 2, pl.INT32)
                                    local_low_search_cumulative = pl.cast(
                                        pl.tile.read(local_low_hist, [pl.cast(local_low_search_middle, pl.INDEX)]),
                                        pl.INT32,
                                    )
                                    if local_low_search_cumulative >= local_rank:
                                        local_low_search_upper = local_low_search_middle
                                    else:
                                        local_low_search_lower = pl.cast(local_low_search_middle + 1, pl.INT32)
                                local_low_search_previous = pl.cast(0, pl.INT32)
                                if local_low_search_lower > 0:
                                    local_low_search_previous = pl.cast(
                                        pl.tile.read(local_low_hist, [pl.cast(local_low_search_lower - 1, pl.INDEX)]),
                                        pl.INT32,
                                    )
                                local_low_search_bin_count = pl.cast(pl.tile.read(local_low_hist, [pl.cast(local_low_search_lower, pl.INDEX)]), pl.INT32) - local_low_search_previous
                                local_rank = pl.cast(local_rank - local_low_search_previous, pl.INT32)
                                local_cutoff = pl.cast(local_cutoff + local_low_search_lower * 1, pl.INT32)
                                local_ties = pl.cast(local_low_search_bin_count - local_rank + 1, pl.INT32)
                            mapping_raw = pl.tile.load(
                                physical, [token, logical_begin],
                                [1, SCORE_SHARD_CACHE], valid_shape=[1, pl.cast(local_width, pl.INDEX)],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            mapping_pad = pl.fillpad(mapping_raw, pad_value=pl.PadValue.min)
                            mapping_full = pl.set_validshape(mapping_pad, 1, SCORE_SHARD_CACHE)
                            local_mapping = pl.reshape(mapping_full, [SCORE_SHARD_CACHE])
                            local_keys = pl.tile.full([INDEX_TOPK], dtype=pl.UINT16, value=0)
                            local_keys = pl.tile.move(local_keys, target_memory=pl.MemorySpace.Vec)
                            local_ids = pl.tile.full([INDEX_TOPK], dtype=pl.INT32, value=-1)
                            local_ids = pl.tile.move(local_ids, target_memory=pl.MemorySpace.Vec)
                            local_select_state = pl.tile.full([128], dtype=pl.INT32, value=0)
                            local_select_state = pl.tile.move(local_select_state, target_memory=pl.MemorySpace.Vec)
                            with pl.reg_scope():
                                local_select_initial_ties = pl.reg.broadcast(local_ties, lanes=64, dtype=pl.INT32)
                                local_select_state = pl.reg.store(local_select_state, 64, local_select_initial_ties)
                            local_select_cutoff = pl.cast(local_cutoff, pl.UINT32)
                            local_select_segments = pl.cast((local_width + 63) // 64, pl.INT32)
                            local_select_offset_pack = pl.tile.full([128], dtype=pl.UINT16, value=0)
                            local_select_offset_pack = pl.tile.move(local_select_offset_pack, target_memory=pl.MemorySpace.Vec)
                            with pl.reg_scope():
                                local_select_mask = pl.reg.full_mask(lanes=64)
                                local_select_pack_mask = pl.reg.full_mask(lanes=128)
                                local_select_positions = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
                                local_select_zero = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                                local_select_one = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
                                local_select_last = pl.reg.broadcast(63, lanes=64, dtype=pl.UINT32)
                                for local_select_segment in pl.hardware_loop(local_select_segments):
                                    local_select_keys16 = pl.reg.load(cached_keys, local_select_segment * 64, lanes=64)
                                    local_select_keys = pl.reg.convert(local_select_keys16, dtype=pl.UINT32)
                                    local_select_ids = pl.reg.load(local_mapping, local_select_segment * 64, lanes=64)
                                    local_select_valid = pl.reg.compares(local_select_ids, 0, local_select_mask, predicate="ge")
                                    local_select_finite = pl.reg.compares(local_select_keys, 127, local_select_valid, predicate="gt")
                                    local_select_strict = pl.reg.compares(local_select_keys, local_select_cutoff, local_select_finite, predicate="gt")
                                    local_select_equal = pl.reg.compares(local_select_keys, local_select_cutoff, local_select_finite, predicate="eq")
                                    local_select_equal_prefix = pl.reg.select(local_select_equal, local_select_one, local_select_zero)
                                    local_select_equal_prior1 = pl.reg.adds(local_select_positions, -1, local_select_mask)
                                    local_select_equal_prior1 = pl.reg.maximum(local_select_equal_prior1, local_select_zero)
                                    local_select_equal_offset1 = pl.reg.interpret_cast(local_select_equal_prior1, dtype=pl.UINT32)
                                    local_select_equal_shifted1 = pl.reg.gather_lanes(local_select_equal_prefix, local_select_equal_offset1)
                                    local_select_equal_tail1 = pl.reg.compares(local_select_positions, 1, local_select_mask, predicate="ge")
                                    local_select_equal_shifted1 = pl.reg.select(local_select_equal_tail1, local_select_equal_shifted1, local_select_zero)
                                    local_select_equal_prefix = pl.reg.add(local_select_equal_prefix, local_select_equal_shifted1)
                                    local_select_equal_prior2 = pl.reg.adds(local_select_positions, -2, local_select_mask)
                                    local_select_equal_prior2 = pl.reg.maximum(local_select_equal_prior2, local_select_zero)
                                    local_select_equal_offset2 = pl.reg.interpret_cast(local_select_equal_prior2, dtype=pl.UINT32)
                                    local_select_equal_shifted2 = pl.reg.gather_lanes(local_select_equal_prefix, local_select_equal_offset2)
                                    local_select_equal_tail2 = pl.reg.compares(local_select_positions, 2, local_select_mask, predicate="ge")
                                    local_select_equal_shifted2 = pl.reg.select(local_select_equal_tail2, local_select_equal_shifted2, local_select_zero)
                                    local_select_equal_prefix = pl.reg.add(local_select_equal_prefix, local_select_equal_shifted2)
                                    local_select_equal_prior4 = pl.reg.adds(local_select_positions, -4, local_select_mask)
                                    local_select_equal_prior4 = pl.reg.maximum(local_select_equal_prior4, local_select_zero)
                                    local_select_equal_offset4 = pl.reg.interpret_cast(local_select_equal_prior4, dtype=pl.UINT32)
                                    local_select_equal_shifted4 = pl.reg.gather_lanes(local_select_equal_prefix, local_select_equal_offset4)
                                    local_select_equal_tail4 = pl.reg.compares(local_select_positions, 4, local_select_mask, predicate="ge")
                                    local_select_equal_shifted4 = pl.reg.select(local_select_equal_tail4, local_select_equal_shifted4, local_select_zero)
                                    local_select_equal_prefix = pl.reg.add(local_select_equal_prefix, local_select_equal_shifted4)
                                    local_select_equal_prior8 = pl.reg.adds(local_select_positions, -8, local_select_mask)
                                    local_select_equal_prior8 = pl.reg.maximum(local_select_equal_prior8, local_select_zero)
                                    local_select_equal_offset8 = pl.reg.interpret_cast(local_select_equal_prior8, dtype=pl.UINT32)
                                    local_select_equal_shifted8 = pl.reg.gather_lanes(local_select_equal_prefix, local_select_equal_offset8)
                                    local_select_equal_tail8 = pl.reg.compares(local_select_positions, 8, local_select_mask, predicate="ge")
                                    local_select_equal_shifted8 = pl.reg.select(local_select_equal_tail8, local_select_equal_shifted8, local_select_zero)
                                    local_select_equal_prefix = pl.reg.add(local_select_equal_prefix, local_select_equal_shifted8)
                                    local_select_equal_prior16 = pl.reg.adds(local_select_positions, -16, local_select_mask)
                                    local_select_equal_prior16 = pl.reg.maximum(local_select_equal_prior16, local_select_zero)
                                    local_select_equal_offset16 = pl.reg.interpret_cast(local_select_equal_prior16, dtype=pl.UINT32)
                                    local_select_equal_shifted16 = pl.reg.gather_lanes(local_select_equal_prefix, local_select_equal_offset16)
                                    local_select_equal_tail16 = pl.reg.compares(local_select_positions, 16, local_select_mask, predicate="ge")
                                    local_select_equal_shifted16 = pl.reg.select(local_select_equal_tail16, local_select_equal_shifted16, local_select_zero)
                                    local_select_equal_prefix = pl.reg.add(local_select_equal_prefix, local_select_equal_shifted16)
                                    local_select_equal_prior32 = pl.reg.adds(local_select_positions, -32, local_select_mask)
                                    local_select_equal_prior32 = pl.reg.maximum(local_select_equal_prior32, local_select_zero)
                                    local_select_equal_offset32 = pl.reg.interpret_cast(local_select_equal_prior32, dtype=pl.UINT32)
                                    local_select_equal_shifted32 = pl.reg.gather_lanes(local_select_equal_prefix, local_select_equal_offset32)
                                    local_select_equal_tail32 = pl.reg.compares(local_select_positions, 32, local_select_mask, predicate="ge")
                                    local_select_equal_shifted32 = pl.reg.select(local_select_equal_tail32, local_select_equal_shifted32, local_select_zero)
                                    local_select_equal_prefix = pl.reg.add(local_select_equal_prefix, local_select_equal_shifted32)
                                    local_select_remaining = pl.reg.load(local_select_state, 64, lanes=64)
                                    local_select_quota = pl.reg.compare(local_select_equal_prefix, local_select_remaining, local_select_mask, predicate="le")
                                    local_select_tied = pl.reg.mask_and(local_select_equal, local_select_quota)
                                    local_select_keep = pl.reg.mask_or(local_select_strict, local_select_tied)
                                    local_select_keep_prefix = pl.reg.select(local_select_keep, local_select_one, local_select_zero)
                                    local_select_keep_prior1 = pl.reg.adds(local_select_positions, -1, local_select_mask)
                                    local_select_keep_prior1 = pl.reg.maximum(local_select_keep_prior1, local_select_zero)
                                    local_select_keep_offset1 = pl.reg.interpret_cast(local_select_keep_prior1, dtype=pl.UINT32)
                                    local_select_keep_shifted1 = pl.reg.gather_lanes(local_select_keep_prefix, local_select_keep_offset1)
                                    local_select_keep_tail1 = pl.reg.compares(local_select_positions, 1, local_select_mask, predicate="ge")
                                    local_select_keep_shifted1 = pl.reg.select(local_select_keep_tail1, local_select_keep_shifted1, local_select_zero)
                                    local_select_keep_prefix = pl.reg.add(local_select_keep_prefix, local_select_keep_shifted1)
                                    local_select_keep_prior2 = pl.reg.adds(local_select_positions, -2, local_select_mask)
                                    local_select_keep_prior2 = pl.reg.maximum(local_select_keep_prior2, local_select_zero)
                                    local_select_keep_offset2 = pl.reg.interpret_cast(local_select_keep_prior2, dtype=pl.UINT32)
                                    local_select_keep_shifted2 = pl.reg.gather_lanes(local_select_keep_prefix, local_select_keep_offset2)
                                    local_select_keep_tail2 = pl.reg.compares(local_select_positions, 2, local_select_mask, predicate="ge")
                                    local_select_keep_shifted2 = pl.reg.select(local_select_keep_tail2, local_select_keep_shifted2, local_select_zero)
                                    local_select_keep_prefix = pl.reg.add(local_select_keep_prefix, local_select_keep_shifted2)
                                    local_select_keep_prior4 = pl.reg.adds(local_select_positions, -4, local_select_mask)
                                    local_select_keep_prior4 = pl.reg.maximum(local_select_keep_prior4, local_select_zero)
                                    local_select_keep_offset4 = pl.reg.interpret_cast(local_select_keep_prior4, dtype=pl.UINT32)
                                    local_select_keep_shifted4 = pl.reg.gather_lanes(local_select_keep_prefix, local_select_keep_offset4)
                                    local_select_keep_tail4 = pl.reg.compares(local_select_positions, 4, local_select_mask, predicate="ge")
                                    local_select_keep_shifted4 = pl.reg.select(local_select_keep_tail4, local_select_keep_shifted4, local_select_zero)
                                    local_select_keep_prefix = pl.reg.add(local_select_keep_prefix, local_select_keep_shifted4)
                                    local_select_keep_prior8 = pl.reg.adds(local_select_positions, -8, local_select_mask)
                                    local_select_keep_prior8 = pl.reg.maximum(local_select_keep_prior8, local_select_zero)
                                    local_select_keep_offset8 = pl.reg.interpret_cast(local_select_keep_prior8, dtype=pl.UINT32)
                                    local_select_keep_shifted8 = pl.reg.gather_lanes(local_select_keep_prefix, local_select_keep_offset8)
                                    local_select_keep_tail8 = pl.reg.compares(local_select_positions, 8, local_select_mask, predicate="ge")
                                    local_select_keep_shifted8 = pl.reg.select(local_select_keep_tail8, local_select_keep_shifted8, local_select_zero)
                                    local_select_keep_prefix = pl.reg.add(local_select_keep_prefix, local_select_keep_shifted8)
                                    local_select_keep_prior16 = pl.reg.adds(local_select_positions, -16, local_select_mask)
                                    local_select_keep_prior16 = pl.reg.maximum(local_select_keep_prior16, local_select_zero)
                                    local_select_keep_offset16 = pl.reg.interpret_cast(local_select_keep_prior16, dtype=pl.UINT32)
                                    local_select_keep_shifted16 = pl.reg.gather_lanes(local_select_keep_prefix, local_select_keep_offset16)
                                    local_select_keep_tail16 = pl.reg.compares(local_select_positions, 16, local_select_mask, predicate="ge")
                                    local_select_keep_shifted16 = pl.reg.select(local_select_keep_tail16, local_select_keep_shifted16, local_select_zero)
                                    local_select_keep_prefix = pl.reg.add(local_select_keep_prefix, local_select_keep_shifted16)
                                    local_select_keep_prior32 = pl.reg.adds(local_select_positions, -32, local_select_mask)
                                    local_select_keep_prior32 = pl.reg.maximum(local_select_keep_prior32, local_select_zero)
                                    local_select_keep_offset32 = pl.reg.interpret_cast(local_select_keep_prior32, dtype=pl.UINT32)
                                    local_select_keep_shifted32 = pl.reg.gather_lanes(local_select_keep_prefix, local_select_keep_offset32)
                                    local_select_keep_tail32 = pl.reg.compares(local_select_positions, 32, local_select_mask, predicate="ge")
                                    local_select_keep_shifted32 = pl.reg.select(local_select_keep_tail32, local_select_keep_shifted32, local_select_zero)
                                    local_select_keep_prefix = pl.reg.add(local_select_keep_prefix, local_select_keep_shifted32)
                                    local_select_count = pl.reg.load(local_select_state, lanes=64)
                                    local_select_destinations = pl.reg.add(local_select_keep_prefix, local_select_count)
                                    local_select_destinations = pl.reg.adds(local_select_destinations, -1, local_select_mask)
                                    local_select_addresses32 = pl.reg.interpret_cast(local_select_destinations, dtype=pl.UINT32)
                                    local_select_address_halves = pl.reg.interpret_cast(local_select_addresses32, dtype=pl.UINT16)
                                    local_select_address_even, local_select_address_odd = pl.reg.dintlv(
                                        local_select_address_halves, local_select_address_halves,
                                        local_select_pack_mask,
                                    )
                                    _local_select_pack_write = pl.reg.store(local_select_offset_pack, value=local_select_address_even)
                                    local_select_addresses16 = pl.reg.load(local_select_offset_pack, lanes=64)
                                    _local_select_ids_write = pl.reg.scatter(
                                        local_ids, local_select_addresses32,
                                        local_select_ids, local_select_keep,
                                    )
                                    _local_select_keys_write = pl.reg.scatter(
                                        local_keys, local_select_addresses16,
                                        local_select_keys16, local_select_keep,
                                    )
                                    local_select_kept_total = pl.reg.gather_lanes(local_select_keep_prefix, local_select_last)
                                    local_select_equal_total = pl.reg.gather_lanes(local_select_equal_prefix, local_select_last)
                                    local_select_next_count = pl.reg.add(local_select_count, local_select_kept_total)
                                    local_select_next_ties = pl.reg.sub(local_select_remaining, local_select_equal_total)
                                    local_select_next_ties = pl.reg.maximum(local_select_next_ties, local_select_zero)
                                    _local_select_count_write = pl.reg.store(local_select_state, value=local_select_next_count)
                                    _local_select_ties_write = pl.reg.store(local_select_state, 64, local_select_next_ties)
                            local_keys_row = pl.reshape(local_keys, [1, INDEX_TOPK])
                            local_ids_row = pl.reshape(local_ids, [1, INDEX_TOPK])
                            candidate_keys = pl.store(local_keys_row, [token, shard * INDEX_TOPK], candidate_keys)
                            candidate_ids = pl.store(local_ids_row, [token, shard * INDEX_TOPK], candidate_ids)
    with pl.spmd(workers, name_hint="idx_topk_merge_reg", deps=[local_done]) as completed:
        merge_worker = pl.tile.get_block_idx()
        total = pl.cast(pl.read(runs, [3, 0]) * panels, pl.INT32)
        owners = pl.cast(pl.min(shards, total), pl.INT32)
        for merge_token in pl.range(merge_worker, num_tokens, workers):
            final_ids = pl.tile.full([INDEX_TOPK], dtype=pl.INT32, value=-1)
            final_ids = pl.tile.move(final_ids, target_memory=pl.MemorySpace.Vec)
            short = pl.cast(0, pl.INT32)
            if short_history_policy == "all_if_fits":
                if pl.read(lengths, [merge_token]) <= INDEX_TOPK:
                    short = pl.cast(1, pl.INT32)
            if short == 1:
                direct_active = pl.min(INDEX_TOPK, width)
                direct_raw = pl.tile.load(
                    physical, [merge_token, 0],
                    [1, INDEX_TOPK], valid_shape=[1, direct_active],
                    target_memory=pl.MemorySpace.Vec,
                )
                direct_pad = pl.fillpad(direct_raw, pad_value=pl.PadValue.min)
                direct_full = pl.set_validshape(direct_pad, 1, INDEX_TOPK)
                direct_ids = pl.reshape(direct_full, [INDEX_TOPK])
                with pl.reg_scope():
                    direct_mask = pl.reg.full_mask(lanes=64)
                    direct_holes = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                    for direct_segment in pl.hardware_loop(INDEX_TOPK // 64):
                        direct_values = pl.reg.load(direct_ids, direct_segment * 64, lanes=64)
                        direct_valid = pl.reg.compares(direct_values, 0, direct_mask, predicate="ge")
                        direct_values = pl.reg.select(direct_valid, direct_values, direct_holes)
                        _direct_write = pl.reg.store(final_ids, direct_segment * 64, direct_values)
            else:
                if total > 0:
                    group = pl.cast(
                        pl.read(runs, [3, merge_token + 1]),
                        pl.INT32,
                    )
                    first_shard = pl.cast(((group * panels + 1) * owners - 1) // total, pl.INT32)
                    last_shard = pl.cast((((group + 1) * panels) * owners - 1) // total, pl.INT32)
                    shard_count = last_shard - first_shard + 1
                    merge_batches = 1 + (pl.max(shard_count - 32, 0) + 30) // 31
                    retained_keys = pl.tile.full([INDEX_TOPK], dtype=pl.UINT16, value=0)
                    retained_keys = pl.tile.move(retained_keys, target_memory=pl.MemorySpace.Vec)
                    retained_ids = pl.tile.full([INDEX_TOPK], dtype=pl.INT32, value=-1)
                    retained_ids = pl.tile.move(retained_ids, target_memory=pl.MemorySpace.Vec)
                    for merge_batch in pl.range(merge_batches):
                        merge_keys = pl.tile.full([SCORE_MERGE_CACHE], dtype=pl.UINT16, value=0)
                        merge_keys = pl.tile.move(merge_keys, target_memory=pl.MemorySpace.Vec)
                        merge_ids = pl.tile.full([SCORE_MERGE_CACHE], dtype=pl.INT32, value=-1)
                        merge_ids = pl.tile.move(merge_ids, target_memory=pl.MemorySpace.Vec)
                        if merge_batch == 0:
                            merge_cursor = pl.cast(first_shard, pl.INT32)
                            merge_take = pl.min(32, shard_count)
                            merge_width = pl.cast(merge_take * INDEX_TOPK, pl.INT32)
                            merge_keys_raw = pl.tile.load(
                                candidate_keys, [merge_token, merge_cursor * INDEX_TOPK],
                                [1, SCORE_MERGE_CACHE], valid_shape=[1, pl.cast(merge_width, pl.INDEX)],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            merge_ids_raw = pl.tile.load(
                                candidate_ids, [merge_token, merge_cursor * INDEX_TOPK],
                                [1, SCORE_MERGE_CACHE], valid_shape=[1, pl.cast(merge_width, pl.INDEX)],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            merge_keys_pad = pl.fillpad(merge_keys_raw, pad_value=pl.PadValue.min)
                            merge_ids_pad = pl.fillpad(merge_ids_raw, pad_value=pl.PadValue.min)
                            merge_keys_full = pl.set_validshape(merge_keys_pad, 1, SCORE_MERGE_CACHE)
                            merge_ids_full = pl.set_validshape(merge_ids_pad, 1, SCORE_MERGE_CACHE)
                            merge_first_keys = pl.reshape(merge_keys_full, [SCORE_MERGE_CACHE])
                            merge_first_ids = pl.reshape(merge_ids_full, [SCORE_MERGE_CACHE])
                            merge_first_segments = pl.cast(merge_width // 64, pl.INT32)
                            with pl.reg_scope():
                                for first_copy in pl.hardware_loop(merge_first_segments):
                                    first_keys = pl.reg.load(merge_first_keys, first_copy * 64, lanes=64)
                                    first_ids = pl.reg.load(merge_first_ids, first_copy * 64, lanes=64)
                                    _first_key_write = pl.reg.store(merge_keys, first_copy * 64, first_keys)
                                    _first_id_write = pl.reg.store(merge_ids, first_copy * 64, first_ids)
                        else:
                            merge_cursor = pl.cast(first_shard + 32 + (merge_batch - 1) * 31, pl.INT32)
                            merge_take = pl.min(31, last_shard - merge_cursor + 1)
                            merge_load_width = pl.cast(merge_take * INDEX_TOPK, pl.INT32)
                            merge_width = pl.cast(INDEX_TOPK + merge_load_width, pl.INT32)
                            merge_next_keys_raw = pl.tile.load(
                                candidate_keys, [merge_token, merge_cursor * INDEX_TOPK],
                                [1, SCORE_MERGE_CACHE - INDEX_TOPK], valid_shape=[1, pl.cast(merge_load_width, pl.INDEX)],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            merge_next_ids_raw = pl.tile.load(
                                candidate_ids, [merge_token, merge_cursor * INDEX_TOPK],
                                [1, SCORE_MERGE_CACHE - INDEX_TOPK], valid_shape=[1, pl.cast(merge_load_width, pl.INDEX)],
                                target_memory=pl.MemorySpace.Vec,
                            )
                            merge_next_keys_pad = pl.fillpad(merge_next_keys_raw, pad_value=pl.PadValue.min)
                            merge_next_ids_pad = pl.fillpad(merge_next_ids_raw, pad_value=pl.PadValue.min)
                            merge_next_keys_full = pl.set_validshape(merge_next_keys_pad, 1, SCORE_MERGE_CACHE - INDEX_TOPK)
                            merge_next_ids_full = pl.set_validshape(merge_next_ids_pad, 1, SCORE_MERGE_CACHE - INDEX_TOPK)
                            merge_next_keys = pl.reshape(merge_next_keys_full, [SCORE_MERGE_CACHE - INDEX_TOPK])
                            merge_next_ids = pl.reshape(merge_next_ids_full, [SCORE_MERGE_CACHE - INDEX_TOPK])
                            merge_next_segments = pl.cast(merge_load_width // 64, pl.INT32)
                            with pl.reg_scope():
                                for carry_copy in pl.hardware_loop(INDEX_TOPK // 64):
                                    carry_keys = pl.reg.load(retained_keys, carry_copy * 64, lanes=64)
                                    carry_ids = pl.reg.load(retained_ids, carry_copy * 64, lanes=64)
                                    _carry_key_write = pl.reg.store(merge_keys, carry_copy * 64, carry_keys)
                                    _carry_id_write = pl.reg.store(merge_ids, carry_copy * 64, carry_ids)
                                for next_copy in pl.hardware_loop(merge_next_segments):
                                    next_keys = pl.reg.load(merge_next_keys, next_copy * 64, lanes=64)
                                    next_ids = pl.reg.load(merge_next_ids, next_copy * 64, lanes=64)
                                    _next_key_write = pl.reg.store(merge_keys, INDEX_TOPK + next_copy * 64, next_keys)
                                    _next_id_write = pl.reg.store(merge_ids, INDEX_TOPK + next_copy * 64, next_ids)
                        merge_high_hist = pl.tile.full([256], dtype=pl.UINT16, value=0)
                        merge_high_hist = pl.tile.move(merge_high_hist, target_memory=pl.MemorySpace.Vec)
                        merge_segments = pl.cast((merge_width + 63) // 64, pl.INT32)
                        with pl.reg_scope():
                            merge_hist_mask = pl.reg.full_mask(lanes=64)
                            for merge_hist_segment in pl.hardware_loop(merge_segments):
                                merge_hist_keys16 = pl.reg.load(merge_keys, merge_hist_segment * 64, lanes=64)
                                merge_hist_keys = pl.reg.convert(merge_hist_keys16, dtype=pl.UINT32)
                                merge_hist_high = pl.reg.shift_rights(merge_hist_keys, 8, merge_hist_mask)
                                merge_hist_signed = pl.reg.interpret_cast(merge_hist_high, dtype=pl.INT32)
                                merge_hist_i8 = pl.reg.convert(merge_hist_signed, dtype=pl.INT8, saturate=False)
                                merge_hist_bytes = pl.reg.interpret_cast(merge_hist_i8, dtype=pl.UINT8)
                                merge_hist_positions = pl.reg.index_gen(pl.cast(merge_hist_segment * 64, pl.INT32), lanes=64, dtype=pl.INT32)
                                merge_hist_active = pl.reg.compares(merge_hist_positions, merge_width, merge_hist_mask, predicate="lt")
                                merge_hist_previous = pl.reg.load(merge_high_hist, lanes=256)
                                merge_hist_next = pl.reg.chist(merge_hist_previous, merge_hist_bytes, merge_hist_active)
                                _merge_hist_write = pl.reg.store(merge_high_hist, value=merge_hist_next)
                        merge_cutoff = pl.cast(127, pl.INT32)
                        merge_ties = pl.cast(INDEX_TOPK, pl.INT32)
                        if merge_width > INDEX_TOPK:
                            merge_rank = pl.cast(merge_width - INDEX_TOPK + 1, pl.INT32)
                            merge_cutoff = pl.cast(0, pl.INT32)
                            merge_high_search_lower = pl.cast(0, pl.INT32)
                            merge_high_search_upper = pl.cast(255, pl.INT32)
                            for merge_high_search_step in pl.range(8):
                                merge_high_search_middle = pl.cast((merge_high_search_lower + merge_high_search_upper) // 2, pl.INT32)
                                merge_high_search_cumulative = pl.cast(
                                    pl.tile.read(merge_high_hist, [pl.cast(merge_high_search_middle, pl.INDEX)]),
                                    pl.INT32,
                                )
                                if merge_high_search_cumulative >= merge_rank:
                                    merge_high_search_upper = merge_high_search_middle
                                else:
                                    merge_high_search_lower = pl.cast(merge_high_search_middle + 1, pl.INT32)
                            merge_high_search_previous = pl.cast(0, pl.INT32)
                            if merge_high_search_lower > 0:
                                merge_high_search_previous = pl.cast(
                                    pl.tile.read(merge_high_hist, [pl.cast(merge_high_search_lower - 1, pl.INDEX)]),
                                    pl.INT32,
                                )
                            _merge_high_search_bin_count = pl.cast(pl.tile.read(merge_high_hist, [pl.cast(merge_high_search_lower, pl.INDEX)]), pl.INT32) - merge_high_search_previous
                            merge_rank = pl.cast(merge_rank - merge_high_search_previous, pl.INT32)
                            merge_cutoff = pl.cast(merge_cutoff + merge_high_search_lower * 256, pl.INT32)
                            merge_low_hist = pl.tile.full([256], dtype=pl.UINT16, value=0)
                            merge_low_hist = pl.tile.move(merge_low_hist, target_memory=pl.MemorySpace.Vec)
                            merge_low_segments = pl.cast((merge_width + 63) // 64, pl.INT32)
                            merge_low_high = pl.cast(merge_cutoff // 256, pl.UINT32)
                            with pl.reg_scope():
                                merge_low_mask = pl.reg.full_mask(lanes=64)
                                merge_low_byte_mask = pl.reg.broadcast(255, lanes=64, dtype=pl.UINT32)
                                for merge_low_segment in pl.hardware_loop(merge_low_segments):
                                    merge_low_keys16 = pl.reg.load(merge_keys, merge_low_segment * 64, lanes=64)
                                    merge_low_keys32 = pl.reg.convert(merge_low_keys16, dtype=pl.UINT32)
                                    merge_low_upper = pl.reg.shift_rights(merge_low_keys32, 8, merge_low_mask)
                                    merge_low_lower = pl.reg.bitwise_and(merge_low_keys32, merge_low_byte_mask)
                                    merge_low_signed = pl.reg.interpret_cast(merge_low_lower, dtype=pl.INT32)
                                    merge_low_bytes_i8 = pl.reg.convert(merge_low_signed, dtype=pl.INT8, saturate=False)
                                    merge_low_bytes = pl.reg.interpret_cast(merge_low_bytes_i8, dtype=pl.UINT8)
                                    merge_low_positions = pl.reg.index_gen(pl.cast(merge_low_segment * 64, pl.INT32), lanes=64, dtype=pl.INT32)
                                    merge_low_active = pl.reg.compares(merge_low_positions, merge_width, merge_low_mask, predicate="lt")
                                    merge_low_matching = pl.reg.compares(merge_low_upper, merge_low_high, merge_low_mask, predicate="eq")
                                    merge_low_selected = pl.reg.mask_and(merge_low_active, merge_low_matching)
                                    merge_low_prior = pl.reg.load(merge_low_hist, lanes=256)
                                    merge_low_next = pl.reg.chist(merge_low_prior, merge_low_bytes, merge_low_selected)
                                    _merge_low_hist_write = pl.reg.store(merge_low_hist, value=merge_low_next)
                            merge_low_search_lower = pl.cast(0, pl.INT32)
                            merge_low_search_upper = pl.cast(255, pl.INT32)
                            for merge_low_search_step in pl.range(8):
                                merge_low_search_middle = pl.cast((merge_low_search_lower + merge_low_search_upper) // 2, pl.INT32)
                                merge_low_search_cumulative = pl.cast(
                                    pl.tile.read(merge_low_hist, [pl.cast(merge_low_search_middle, pl.INDEX)]),
                                    pl.INT32,
                                )
                                if merge_low_search_cumulative >= merge_rank:
                                    merge_low_search_upper = merge_low_search_middle
                                else:
                                    merge_low_search_lower = pl.cast(merge_low_search_middle + 1, pl.INT32)
                            merge_low_search_previous = pl.cast(0, pl.INT32)
                            if merge_low_search_lower > 0:
                                merge_low_search_previous = pl.cast(
                                    pl.tile.read(merge_low_hist, [pl.cast(merge_low_search_lower - 1, pl.INDEX)]),
                                    pl.INT32,
                                )
                            merge_low_search_bin_count = pl.cast(pl.tile.read(merge_low_hist, [pl.cast(merge_low_search_lower, pl.INDEX)]), pl.INT32) - merge_low_search_previous
                            merge_rank = pl.cast(merge_rank - merge_low_search_previous, pl.INT32)
                            merge_cutoff = pl.cast(merge_cutoff + merge_low_search_lower * 1, pl.INT32)
                            merge_ties = pl.cast(merge_low_search_bin_count - merge_rank + 1, pl.INT32)
                        selected_merge_keys = pl.tile.full([INDEX_TOPK], dtype=pl.UINT16, value=0)
                        selected_merge_keys = pl.tile.move(selected_merge_keys, target_memory=pl.MemorySpace.Vec)
                        selected_merge_ids = pl.tile.full([INDEX_TOPK], dtype=pl.INT32, value=-1)
                        selected_merge_ids = pl.tile.move(selected_merge_ids, target_memory=pl.MemorySpace.Vec)
                        merge_select_state = pl.tile.full([128], dtype=pl.INT32, value=0)
                        merge_select_state = pl.tile.move(merge_select_state, target_memory=pl.MemorySpace.Vec)
                        with pl.reg_scope():
                            merge_select_initial_ties = pl.reg.broadcast(merge_ties, lanes=64, dtype=pl.INT32)
                            merge_select_state = pl.reg.store(merge_select_state, 64, merge_select_initial_ties)
                        merge_select_cutoff = pl.cast(merge_cutoff, pl.UINT32)
                        merge_select_segments = pl.cast((merge_width + 63) // 64, pl.INT32)
                        merge_select_offset_pack = pl.tile.full([128], dtype=pl.UINT16, value=0)
                        merge_select_offset_pack = pl.tile.move(merge_select_offset_pack, target_memory=pl.MemorySpace.Vec)
                        with pl.reg_scope():
                            merge_select_mask = pl.reg.full_mask(lanes=64)
                            merge_select_pack_mask = pl.reg.full_mask(lanes=128)
                            merge_select_positions = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
                            merge_select_zero = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                            merge_select_one = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
                            merge_select_last = pl.reg.broadcast(63, lanes=64, dtype=pl.UINT32)
                            for merge_select_segment in pl.hardware_loop(merge_select_segments):
                                merge_select_keys16 = pl.reg.load(merge_keys, merge_select_segment * 64, lanes=64)
                                merge_select_keys = pl.reg.convert(merge_select_keys16, dtype=pl.UINT32)
                                merge_select_ids = pl.reg.load(merge_ids, merge_select_segment * 64, lanes=64)
                                merge_select_valid = pl.reg.compares(merge_select_ids, 0, merge_select_mask, predicate="ge")
                                merge_select_finite = pl.reg.compares(merge_select_keys, 127, merge_select_valid, predicate="gt")
                                merge_select_strict = pl.reg.compares(merge_select_keys, merge_select_cutoff, merge_select_finite, predicate="gt")
                                merge_select_equal = pl.reg.compares(merge_select_keys, merge_select_cutoff, merge_select_finite, predicate="eq")
                                merge_select_equal_prefix = pl.reg.select(merge_select_equal, merge_select_one, merge_select_zero)
                                merge_select_equal_prior1 = pl.reg.adds(merge_select_positions, -1, merge_select_mask)
                                merge_select_equal_prior1 = pl.reg.maximum(merge_select_equal_prior1, merge_select_zero)
                                merge_select_equal_offset1 = pl.reg.interpret_cast(merge_select_equal_prior1, dtype=pl.UINT32)
                                merge_select_equal_shifted1 = pl.reg.gather_lanes(merge_select_equal_prefix, merge_select_equal_offset1)
                                merge_select_equal_tail1 = pl.reg.compares(merge_select_positions, 1, merge_select_mask, predicate="ge")
                                merge_select_equal_shifted1 = pl.reg.select(merge_select_equal_tail1, merge_select_equal_shifted1, merge_select_zero)
                                merge_select_equal_prefix = pl.reg.add(merge_select_equal_prefix, merge_select_equal_shifted1)
                                merge_select_equal_prior2 = pl.reg.adds(merge_select_positions, -2, merge_select_mask)
                                merge_select_equal_prior2 = pl.reg.maximum(merge_select_equal_prior2, merge_select_zero)
                                merge_select_equal_offset2 = pl.reg.interpret_cast(merge_select_equal_prior2, dtype=pl.UINT32)
                                merge_select_equal_shifted2 = pl.reg.gather_lanes(merge_select_equal_prefix, merge_select_equal_offset2)
                                merge_select_equal_tail2 = pl.reg.compares(merge_select_positions, 2, merge_select_mask, predicate="ge")
                                merge_select_equal_shifted2 = pl.reg.select(merge_select_equal_tail2, merge_select_equal_shifted2, merge_select_zero)
                                merge_select_equal_prefix = pl.reg.add(merge_select_equal_prefix, merge_select_equal_shifted2)
                                merge_select_equal_prior4 = pl.reg.adds(merge_select_positions, -4, merge_select_mask)
                                merge_select_equal_prior4 = pl.reg.maximum(merge_select_equal_prior4, merge_select_zero)
                                merge_select_equal_offset4 = pl.reg.interpret_cast(merge_select_equal_prior4, dtype=pl.UINT32)
                                merge_select_equal_shifted4 = pl.reg.gather_lanes(merge_select_equal_prefix, merge_select_equal_offset4)
                                merge_select_equal_tail4 = pl.reg.compares(merge_select_positions, 4, merge_select_mask, predicate="ge")
                                merge_select_equal_shifted4 = pl.reg.select(merge_select_equal_tail4, merge_select_equal_shifted4, merge_select_zero)
                                merge_select_equal_prefix = pl.reg.add(merge_select_equal_prefix, merge_select_equal_shifted4)
                                merge_select_equal_prior8 = pl.reg.adds(merge_select_positions, -8, merge_select_mask)
                                merge_select_equal_prior8 = pl.reg.maximum(merge_select_equal_prior8, merge_select_zero)
                                merge_select_equal_offset8 = pl.reg.interpret_cast(merge_select_equal_prior8, dtype=pl.UINT32)
                                merge_select_equal_shifted8 = pl.reg.gather_lanes(merge_select_equal_prefix, merge_select_equal_offset8)
                                merge_select_equal_tail8 = pl.reg.compares(merge_select_positions, 8, merge_select_mask, predicate="ge")
                                merge_select_equal_shifted8 = pl.reg.select(merge_select_equal_tail8, merge_select_equal_shifted8, merge_select_zero)
                                merge_select_equal_prefix = pl.reg.add(merge_select_equal_prefix, merge_select_equal_shifted8)
                                merge_select_equal_prior16 = pl.reg.adds(merge_select_positions, -16, merge_select_mask)
                                merge_select_equal_prior16 = pl.reg.maximum(merge_select_equal_prior16, merge_select_zero)
                                merge_select_equal_offset16 = pl.reg.interpret_cast(merge_select_equal_prior16, dtype=pl.UINT32)
                                merge_select_equal_shifted16 = pl.reg.gather_lanes(merge_select_equal_prefix, merge_select_equal_offset16)
                                merge_select_equal_tail16 = pl.reg.compares(merge_select_positions, 16, merge_select_mask, predicate="ge")
                                merge_select_equal_shifted16 = pl.reg.select(merge_select_equal_tail16, merge_select_equal_shifted16, merge_select_zero)
                                merge_select_equal_prefix = pl.reg.add(merge_select_equal_prefix, merge_select_equal_shifted16)
                                merge_select_equal_prior32 = pl.reg.adds(merge_select_positions, -32, merge_select_mask)
                                merge_select_equal_prior32 = pl.reg.maximum(merge_select_equal_prior32, merge_select_zero)
                                merge_select_equal_offset32 = pl.reg.interpret_cast(merge_select_equal_prior32, dtype=pl.UINT32)
                                merge_select_equal_shifted32 = pl.reg.gather_lanes(merge_select_equal_prefix, merge_select_equal_offset32)
                                merge_select_equal_tail32 = pl.reg.compares(merge_select_positions, 32, merge_select_mask, predicate="ge")
                                merge_select_equal_shifted32 = pl.reg.select(merge_select_equal_tail32, merge_select_equal_shifted32, merge_select_zero)
                                merge_select_equal_prefix = pl.reg.add(merge_select_equal_prefix, merge_select_equal_shifted32)
                                merge_select_remaining = pl.reg.load(merge_select_state, 64, lanes=64)
                                merge_select_quota = pl.reg.compare(merge_select_equal_prefix, merge_select_remaining, merge_select_mask, predicate="le")
                                merge_select_tied = pl.reg.mask_and(merge_select_equal, merge_select_quota)
                                merge_select_keep = pl.reg.mask_or(merge_select_strict, merge_select_tied)
                                merge_select_keep_prefix = pl.reg.select(merge_select_keep, merge_select_one, merge_select_zero)
                                merge_select_keep_prior1 = pl.reg.adds(merge_select_positions, -1, merge_select_mask)
                                merge_select_keep_prior1 = pl.reg.maximum(merge_select_keep_prior1, merge_select_zero)
                                merge_select_keep_offset1 = pl.reg.interpret_cast(merge_select_keep_prior1, dtype=pl.UINT32)
                                merge_select_keep_shifted1 = pl.reg.gather_lanes(merge_select_keep_prefix, merge_select_keep_offset1)
                                merge_select_keep_tail1 = pl.reg.compares(merge_select_positions, 1, merge_select_mask, predicate="ge")
                                merge_select_keep_shifted1 = pl.reg.select(merge_select_keep_tail1, merge_select_keep_shifted1, merge_select_zero)
                                merge_select_keep_prefix = pl.reg.add(merge_select_keep_prefix, merge_select_keep_shifted1)
                                merge_select_keep_prior2 = pl.reg.adds(merge_select_positions, -2, merge_select_mask)
                                merge_select_keep_prior2 = pl.reg.maximum(merge_select_keep_prior2, merge_select_zero)
                                merge_select_keep_offset2 = pl.reg.interpret_cast(merge_select_keep_prior2, dtype=pl.UINT32)
                                merge_select_keep_shifted2 = pl.reg.gather_lanes(merge_select_keep_prefix, merge_select_keep_offset2)
                                merge_select_keep_tail2 = pl.reg.compares(merge_select_positions, 2, merge_select_mask, predicate="ge")
                                merge_select_keep_shifted2 = pl.reg.select(merge_select_keep_tail2, merge_select_keep_shifted2, merge_select_zero)
                                merge_select_keep_prefix = pl.reg.add(merge_select_keep_prefix, merge_select_keep_shifted2)
                                merge_select_keep_prior4 = pl.reg.adds(merge_select_positions, -4, merge_select_mask)
                                merge_select_keep_prior4 = pl.reg.maximum(merge_select_keep_prior4, merge_select_zero)
                                merge_select_keep_offset4 = pl.reg.interpret_cast(merge_select_keep_prior4, dtype=pl.UINT32)
                                merge_select_keep_shifted4 = pl.reg.gather_lanes(merge_select_keep_prefix, merge_select_keep_offset4)
                                merge_select_keep_tail4 = pl.reg.compares(merge_select_positions, 4, merge_select_mask, predicate="ge")
                                merge_select_keep_shifted4 = pl.reg.select(merge_select_keep_tail4, merge_select_keep_shifted4, merge_select_zero)
                                merge_select_keep_prefix = pl.reg.add(merge_select_keep_prefix, merge_select_keep_shifted4)
                                merge_select_keep_prior8 = pl.reg.adds(merge_select_positions, -8, merge_select_mask)
                                merge_select_keep_prior8 = pl.reg.maximum(merge_select_keep_prior8, merge_select_zero)
                                merge_select_keep_offset8 = pl.reg.interpret_cast(merge_select_keep_prior8, dtype=pl.UINT32)
                                merge_select_keep_shifted8 = pl.reg.gather_lanes(merge_select_keep_prefix, merge_select_keep_offset8)
                                merge_select_keep_tail8 = pl.reg.compares(merge_select_positions, 8, merge_select_mask, predicate="ge")
                                merge_select_keep_shifted8 = pl.reg.select(merge_select_keep_tail8, merge_select_keep_shifted8, merge_select_zero)
                                merge_select_keep_prefix = pl.reg.add(merge_select_keep_prefix, merge_select_keep_shifted8)
                                merge_select_keep_prior16 = pl.reg.adds(merge_select_positions, -16, merge_select_mask)
                                merge_select_keep_prior16 = pl.reg.maximum(merge_select_keep_prior16, merge_select_zero)
                                merge_select_keep_offset16 = pl.reg.interpret_cast(merge_select_keep_prior16, dtype=pl.UINT32)
                                merge_select_keep_shifted16 = pl.reg.gather_lanes(merge_select_keep_prefix, merge_select_keep_offset16)
                                merge_select_keep_tail16 = pl.reg.compares(merge_select_positions, 16, merge_select_mask, predicate="ge")
                                merge_select_keep_shifted16 = pl.reg.select(merge_select_keep_tail16, merge_select_keep_shifted16, merge_select_zero)
                                merge_select_keep_prefix = pl.reg.add(merge_select_keep_prefix, merge_select_keep_shifted16)
                                merge_select_keep_prior32 = pl.reg.adds(merge_select_positions, -32, merge_select_mask)
                                merge_select_keep_prior32 = pl.reg.maximum(merge_select_keep_prior32, merge_select_zero)
                                merge_select_keep_offset32 = pl.reg.interpret_cast(merge_select_keep_prior32, dtype=pl.UINT32)
                                merge_select_keep_shifted32 = pl.reg.gather_lanes(merge_select_keep_prefix, merge_select_keep_offset32)
                                merge_select_keep_tail32 = pl.reg.compares(merge_select_positions, 32, merge_select_mask, predicate="ge")
                                merge_select_keep_shifted32 = pl.reg.select(merge_select_keep_tail32, merge_select_keep_shifted32, merge_select_zero)
                                merge_select_keep_prefix = pl.reg.add(merge_select_keep_prefix, merge_select_keep_shifted32)
                                merge_select_count = pl.reg.load(merge_select_state, lanes=64)
                                merge_select_destinations = pl.reg.add(merge_select_keep_prefix, merge_select_count)
                                merge_select_destinations = pl.reg.adds(merge_select_destinations, -1, merge_select_mask)
                                merge_select_addresses32 = pl.reg.interpret_cast(merge_select_destinations, dtype=pl.UINT32)
                                merge_select_address_halves = pl.reg.interpret_cast(merge_select_addresses32, dtype=pl.UINT16)
                                merge_select_address_even, merge_select_address_odd = pl.reg.dintlv(
                                    merge_select_address_halves, merge_select_address_halves,
                                    merge_select_pack_mask,
                                )
                                _merge_select_pack_write = pl.reg.store(merge_select_offset_pack, value=merge_select_address_even)
                                merge_select_addresses16 = pl.reg.load(merge_select_offset_pack, lanes=64)
                                _merge_select_ids_write = pl.reg.scatter(
                                    selected_merge_ids, merge_select_addresses32,
                                    merge_select_ids, merge_select_keep,
                                )
                                _merge_select_keys_write = pl.reg.scatter(
                                    selected_merge_keys, merge_select_addresses16,
                                    merge_select_keys16, merge_select_keep,
                                )
                                merge_select_kept_total = pl.reg.gather_lanes(merge_select_keep_prefix, merge_select_last)
                                merge_select_equal_total = pl.reg.gather_lanes(merge_select_equal_prefix, merge_select_last)
                                merge_select_next_count = pl.reg.add(merge_select_count, merge_select_kept_total)
                                merge_select_next_ties = pl.reg.sub(merge_select_remaining, merge_select_equal_total)
                                merge_select_next_ties = pl.reg.maximum(merge_select_next_ties, merge_select_zero)
                                _merge_select_count_write = pl.reg.store(merge_select_state, value=merge_select_next_count)
                                _merge_select_ties_write = pl.reg.store(merge_select_state, 64, merge_select_next_ties)
                        retained_keys = selected_merge_keys
                        retained_ids = selected_merge_ids
                    final_ids = retained_ids
            final_row = pl.reshape(final_ids, [1, INDEX_TOPK])
            output = pl.store(final_row, [merge_token, 0], output)
        pl.system.fence()
    return completed


@pl.jit.incore(level=pl.Level.AIV)
def _prepare_wide_reindex(
    table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor, counts: pl.Tensor,
    safe_table: pl.Out[pl.Tensor], visible: pl.Out[pl.Tensor], pool_lengths: pl.Out[pl.Tensor],
    pages: pl.Scalar[pl.INDEX], page_rows: pl.Scalar[pl.INDEX],
    capacity: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INT32],
):
    requests = pl.tensor.dim(safe_table, 0)
    columns = pl.tensor.dim(safe_table, 1)
    for table_row in pl.range(requests):
        for column in pl.range(columns):
            page = pl.read(table, [table_row * columns + column])
            valid = pl.cast(0, pl.INT32)
            if 0 <= page and page < pages:
                valid = page
            pl.write(safe_table, [table_row, column], valid)
    for token in pl.range(active):
        request = pl.read(ids, [token])
        length = pl.cast(0, pl.INT32)
        if 0 <= request and request < requests:
            length = pl.cast(pl.max(0, pl.min(pl.read(lengths, [token]), columns * page_rows)), pl.INT32)
        count = pl.max(0, pl.min(pl.read(counts, [token]), capacity))
        pl.write(visible, [token], length)
        pl.write(pool_lengths, [token], pl.cast(count * CANDIDATE_BLOCK_SIZE, pl.INT32))
    pl.system.fence()
    return safe_table, visible, pool_lengths


@pl.jit.incore(level=pl.Level.AIV)
def _gather_wide_reindex_scores(
    ranks: pl.Tensor, table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor,
    pool_ids: pl.Tensor, pool_lengths: pl.Tensor, scores: pl.Out[pl.Tensor], physical: pl.Out[pl.Tensor],
    pages: pl.Scalar[pl.INDEX], page_rows: pl.Scalar[pl.INDEX], table_width: pl.Scalar[pl.INDEX],
    capacity: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INT32],
):
    width = pl.tensor.dim(scores, 1)
    for token in pl.range(pl.tile.get_block_idx(), active, pl.tile.get_block_num()):
        request = pl.read(ids, [token])
        visible = pl.read(lengths, [token])
        count = pl.read(pool_lengths, [token]) // CANDIDATE_BLOCK_SIZE
        for slot in pl.range(width // CANDIDATE_BLOCK_SIZE):
            physical_begin = pl.cast(-1, pl.INT32)
            logical_begin = pl.cast(0, pl.INDEX)
            if slot < count:
                block = pl.cast(pl.read(pool_ids, [token * capacity + slot]), pl.INDEX)
                if 0 <= block and block < (visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE:
                    logical_begin = block * CANDIDATE_BLOCK_SIZE
                    page = pl.read(table, [request * table_width + logical_begin // page_rows])
                    if 0 <= page and page < pages:
                        physical_begin = pl.cast(page * page_rows + logical_begin % page_rows, pl.INT32)
            for row in pl.range(CANDIDATE_BLOCK_SIZE):
                score = pl.cast(0xFF80, pl.UINT16)  # BF16 negative infinity.
                position = pl.cast(-1, pl.INT32)
                if physical_begin >= 0 and logical_begin + row < visible:
                    score = pl.read(ranks, [token, logical_begin + row])
                    position = physical_begin + pl.cast(row, pl.INT32)
                column = slot * CANDIDATE_BLOCK_SIZE + row
                pl.write(scores, [token, column], score)
                pl.write(physical, [token, column], position)
    pl.system.fence()
    return scores, physical


@pl.jit.inline(auto_scope=False)
def _score_wide_reindex(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, keys: pl.Tensor, scales: pl.Tensor,
    table: pl.Tensor, ids: pl.Tensor, lengths: pl.Tensor, output: pl.Tensor,
    pool_ids: pl.Tensor, counts: pl.Tensor, active: pl.Scalar[pl.INT32],
):
    tokens = pl.tensor.dim(query, 0)
    pages = pl.tensor.dim(keys, 0)
    page_rows = pl.tensor.dim(keys, 1)
    requests = pl.tensor.dim(table, 0)
    columns = pl.tensor.dim(table, 1)
    capacity = pl.tensor.dim(pool_ids, 1)
    cache_rows = pages * page_rows
    packed_keys = pl.reshape(keys, [cache_rows, INDEX_DIM // 2])
    packed_scales = pl.reshape(scales, [cache_rows, _SCALE_COUNT])
    target = pl.reshape(output, [tokens, INDEX_TOPK])
    packed_table: pl.Tensor[[requests, columns], pl.INT32] = copy_index_metadata(table)
    packed_pool: pl.Tensor[[tokens, capacity], pl.INT32] = copy_index_metadata(pool_ids)
    safe_table = pl.create_tensor([requests, columns], dtype=pl.INT32)
    table_entries = pl.reshape(packed_table, [requests * columns])
    pool_entries = pl.reshape(packed_pool, [tokens * capacity])
    visible = pl.create_tensor([tokens], dtype=pl.INT32)
    pool_lengths = pl.create_tensor([tokens], dtype=pl.INT32)
    with pl.spmd(1, name_hint="prepare_wide_reindex") as layout_ready:
        safe_pages, visible_rows, packed_lengths = _prepare_wide_reindex(
            table_entries, ids, lengths, counts, safe_table, visible, pool_lengths, pages, page_rows, capacity, active,
        )
    metadata = prepare_score_metadata(ids, visible_rows, active)
    ranks = pl.create_tensor([tokens, columns * page_rows], dtype=pl.UINT16)
    route = pl.create_tensor([1, 16], dtype=pl.INT32)
    workers = pl.min(32, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="score_wide_reindex", sync_start=True) as scored:
        logical = _score_prefix_group(query, query_scale, weights, packed_keys, packed_scales, safe_pages, ids, visible_rows,
                                       metadata, ranks, active, route, 0, page_rows, True)
    # Scalar stores from adjacent tokens must own different cache lines.
    width = (capacity + 31) // 32 * 32 * CANDIDATE_BLOCK_SIZE
    scores = pl.create_tensor([tokens, width], dtype=pl.UINT16)
    physical = pl.create_tensor([tokens, width], dtype=pl.INT32)
    with pl.spmd(64, name_hint="gather_wide_reindex_scores", deps=[scored, layout_ready]) as gathered:
        compact, mapping = _gather_wide_reindex_scores(
            logical, table_entries, ids, visible_rows, pool_entries, packed_lengths, scores, physical,
            pages, page_rows, columns, capacity, active,
        )
    runs = pl.create_tensor([4, tokens + 1], dtype=pl.INT32)
    runs_ready = _plan_score_runs(ids, packed_lengths, runs, active, width, gathered)
    panels = (width + SCORE_TILE - 1) // SCORE_TILE
    max_panels = SCORE_SHARD_CACHE // SCORE_TILE
    shards = pl.cast(pl.max(workers, (active * panels + max_panels - 1) // max_panels), pl.INT32)
    _select_index_topk_sharded(compact, mapping, packed_lengths, runs, target, active, shards, runs_ready, "score", True)


@pl.jit.inline(auto_scope=False)
def score_select_paged_pypto(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    index_cache: pl.Tensor,
    index_cache_scale: pl.Tensor,
    block_table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    scores: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    cache_ready: pl.Scalar[pl.TASK_ID],
    query_ready: pl.Scalar[pl.TASK_ID],
    weights_ready: pl.Scalar[pl.TASK_ID],
    pool_capacity: pl.Scalar[pl.INDEX],
    short_history_policy: pl.constexpr = "score",
):
    tokens = pl.tensor.dim(scores, 0)
    width = pl.tensor.dim(scores, 1)
    physical = pl.create_tensor([tokens, width], dtype=pl.INT32)
    run_stride = tokens + 1
    runs = pl.create_tensor([4, run_stride], dtype=pl.INT32)
    runs_ready = _plan_score_runs(request_ids, lengths, runs, num_tokens, width, cache_ready)
    completed = _score_index_rows(
        query, query_scale, weights,
        index_cache, index_cache_scale,
        block_table, request_ids, lengths,
        scores, physical, runs, runs_ready,
        num_tokens, cache_ready, query_ready, weights_ready,
    )
    panels = (width + SCORE_TILE - 1) // SCORE_TILE
    run_count = pl.cast(
        pl.read(runs, [3, 0]),
        pl.INDEX,
    )
    workers = pl.max(1, pl.min(32, pl.system.available_cluster_count()))
    shards = pl.cast(workers, pl.INT32)
    if panels > 100:
        shards = pl.cast(
            pl.max(workers, (run_count * panels + 99) // 100),
            pl.INT32,
        )
    selected = _select_index_topk_sharded(
        scores, physical, lengths, runs, output, num_tokens, shards, completed, short_history_policy, False,
    )
    return selected, completed


@pl.jit.inline(auto_scope=False)
def project_index_weights(
    source: pl.Tensor,
    weight: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    tokens = pl.tensor.dim(source, 0)
    partials = pl.create_tensor([INDEX_WEIGHT_K_SPLIT_TILE * tokens, INDEX_H], dtype=pl.FP32)
    blocks = (num_tokens + 79) // 80
    with pl.spmd(INDEX_WEIGHT_K_SPLIT_TILE, name_hint="proj_idx_w"):
        split = pl.tile.get_block_idx()
        begin = split * (D // INDEX_WEIGHT_K_SPLIT_TILE)
        for block in pl.range(blocks):
            row = block * 80
            rows = pl.min(80, num_tokens - row)
            a = pl.load(source, [row, begin], [80, INDEX_WEIGHT_K_TILE], valid_shape=[rows, INDEX_WEIGHT_K_TILE], target_memory=pl.MemorySpace.Mat)
            w = pl.load(weight, [begin, 0], [INDEX_WEIGHT_K_TILE, INDEX_H], target_memory=pl.MemorySpace.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            full_a = pl.set_validshape(a, 80, INDEX_WEIGHT_K_TILE)
            acc = pl.matmul(full_a, w)
            k_begin = begin + INDEX_WEIGHT_K_TILE
            k_end = begin + D // INDEX_WEIGHT_K_SPLIT_TILE
            for k in pl.pipeline(k_begin, k_end, INDEX_WEIGHT_K_TILE, stage=2):
                a = pl.load(source, [row, k], [80, INDEX_WEIGHT_K_TILE], valid_shape=[rows, INDEX_WEIGHT_K_TILE], target_memory=pl.MemorySpace.Mat)
                w = pl.load(weight, [k, 0], [INDEX_WEIGHT_K_TILE, INDEX_H], target_memory=pl.MemorySpace.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                full_a = pl.set_validshape(a, 80, INDEX_WEIGHT_K_TILE)
                acc = pl.matmul_acc(acc, full_a, w)
            value = pl.set_validshape(acc, rows, INDEX_H)
            partials = pl.store(value, [split * tokens + row, 0], partials)
    with pl.spmd(pl.max(pl.min((num_tokens + 15) // 16, 8), 1), name_hint="reduce_idx_w"):
        worker = pl.tile.get_block_idx()
        workers = pl.tile.get_block_num()
        for row in pl.range(worker * 16, num_tokens, workers * 16):
            rows = pl.min(16, num_tokens - row)
            reduced = pl.load(partials, [row, 0], [16, INDEX_H], valid_shape=[rows, INDEX_H])
            for split in pl.range(1, INDEX_WEIGHT_K_SPLIT_TILE):
                partial_value = pl.load(partials, [split * tokens + row, 0], [16, INDEX_H], valid_shape=[rows, INDEX_H])
                reduced = pl.add(reduced, partial_value)
            rounded = pl.cast(reduced, pl.BF16, mode="rint")
            output = pl.store(rounded, [row, 0], output)
    return output


@pl.jit.inline(auto_scope=False)
def c1a_index(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[
        [Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN
    ],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    projection_payload: pl.Tensor,
    projection_scale_backing: pl.Tensor,
) -> tuple[
    pl.Tensor[[T_DYN, INDEX_H * INDEX_DIM // 2], pl.UINT8],
    pl.Tensor[[T_DYN, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], pl.FP8E8M0],
    pl.Tensor[[T_DYN, INDEX_H], pl.BF16],
]:
    tokens = pl.tensor.dim(x, 0)
    query = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    query_scale = pl.create_tensor([tokens, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], dtype=pl.FP8E8M0)
    idx_q_pypto(
        projection_payload, index_wq_b, projection_scale_backing, index_wq_b_scale,
        cos, sin, query, query_scale,
        num_tokens, pl.system.task_invalid(),
        worker_limit=INDEX_H // 2, route=projection_payload, guarded=False,
    )
    weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    project_index_weights(x, index_weights_proj, weights, num_tokens)
    return query, query_scale, weights


@pl.jit.inline(auto_scope=False)
def project_index_key(
    source: pl.Tensor,
    weight: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    max_workers: pl.constexpr,
):
    return gemm_bf16_to_bf16(
        source, weight, output, num_tokens,
        width=HEAD_DIM, output_width=INDEX_DIM, n_tile=INDEX_PROJ_N_TILE, k_tile=INDEX_PROJ_K_TILE,
        workers=max_workers, name_hint='proj_idx_k',
    )


@pl.jit.extern(core_type="aiv", source=LI_SOURCE, include_dirs=LI_INCLUDES)
def _deepseek_select(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    table: pl.Tensor,
    request_ids: pl.Tensor,
    mode: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT64],
    sorted_index: pl.Scalar[pl.INT64],
    page_rows: pl.Scalar[pl.INT64],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="aiv", source=LI_SOURCE, include_dirs=LI_INCLUDES)
def _rank_truncated_pool(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    mode: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT64],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def deepseek_select_attention(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    physical: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INT64],
    sorted_index: pl.constexpr = False,
):
    active = pl.cast(num_tokens, pl.INT64)
    native_sorted = pl.cast(sorted_index, pl.INT64)
    with pl.spmd(64, name_hint="qli_deepseek_attention_select"):
        _deepseek_select(
            scores, lengths, physical, table, request_ids,
            ATTENTION, active, native_sorted, page_rows,
        )


@pl.jit.incore
def _index_pool_select_radix(
    scores: pl.Tensor, lengths: pl.Tensor, output: pl.Out[pl.Tensor], counts: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32], packed: pl.constexpr,
):
    """Preserve ordered FP32 keys and radix rank selection before stable compaction."""
    positions = pl.tensor.dim(scores, 1)
    capacity = pl.tensor.dim(output, 1)
    token = pl.tile.get_block_idx()
    keys = pl.create_tile([32768], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    visible = pl.cast(0, pl.INDEX)
    if token < active:
        visible = pl.min(pl.max(pl.read(lengths, [token]), 0), positions)
    blocks = (visible + 7) // 8
    selected = pl.min(pl.min(blocks, capacity), 2048)
    result = pl.tile.full([1, 2048], dtype=pl.INT32, value=-1)
    if blocks > selected:
        for base in pl.range(0, blocks, 1024):
            valid = pl.min(1024, blocks - base)
            if packed:
                raw = pl.load(scores, [token, base], [1, 1024], valid_shape=[1, valid])
                maxima = pl.reshape(raw, [1024])
            else:
                size = pl.min(8192, positions - base * 8)
                raw = pl.load(scores, [token, base * 8], [1, 8192], valid_shape=[1, size])
                padded = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
                grouped = pl.reshape(padded, [1024, 8])
                scratch = pl.create_tile([1024, 8], dtype=pl.FP32)
                maxima = pl.reshape(pl.row_max(grouped, tmp_tile=scratch), [1024])
            maxima_ub = pl.tile.move(maxima, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=64)
                lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                sign = pl.reg.broadcast(2147483648, lanes=64, dtype=pl.UINT32)
                lower = pl.reg.broadcast(246811957, lanes=64, dtype=pl.UINT32)
                newest_key = pl.reg.broadcast(4048155338, lanes=64, dtype=pl.UINT32)
                for chunk in pl.hardware_loop((valid + 63) // 64):
                    mask = pl.reg.active_mask(pl.min(64, valid - chunk * 64), lanes=64)
                    value = pl.reg.load(maxima_ub, chunk * 64, lanes=64)
                    if packed:
                        bits = pl.reg.interpret_cast(value, dtype=pl.UINT32)
                        key = pl.reg.maximum(bits, lower, mask)
                    else:
                        value = pl.reg.maximums(value, -1e30, mask)
                        value = pl.reg.adds(value, 0.0, mask)
                        bits = pl.reg.interpret_cast(value, dtype=pl.UINT32)
                        negative = pl.reg.compares(bits, 2147483648, mask, predicate="ge")
                        positive_key = pl.reg.bitwise_xor(bits, sign, mask)
                        negative_key = pl.reg.bitwise_not(bits, mask)
                        key = pl.reg.select(negative, negative_key, positive_key)
                    ids = pl.reg.adds(lane, pl.cast(base + chunk * 64, pl.UINT32), mask)
                    newest = pl.reg.compares(ids, pl.cast(blocks - 1, pl.UINT32), mask, predicate="eq")
                    key = pl.reg.select(newest, newest_key, key)
                    _encoded = pl.reg.store(keys, (base // 64 + chunk) * 64, key, full)
        histogram = pl.array.create(256, pl.INT32)
        cutoff = pl.cast(0, pl.UINT32)
        rank = blocks - selected + 1
        for byte in pl.range(4):
            shift = (3 - byte) * 8
            for bin_id in pl.range(256):
                histogram[bin_id] = pl.cast(0, pl.INT32)
            for index in pl.range(blocks):
                scalar_key = pl.tile.read(keys, [index])
                if byte == 0 or (scalar_key >> (shift + 8)) == (cutoff >> (shift + 8)):
                    bin_id = pl.cast((scalar_key >> shift) & 255, pl.INDEX)
                    histogram[bin_id] = pl.cast(histogram[bin_id] + 1, pl.INT32)
            prefix_count = pl.cast(0, pl.INDEX)
            chosen = pl.cast(0, pl.INDEX)
            previous = pl.cast(0, pl.INDEX)
            found = pl.cast(0, pl.INDEX)
            for bin_id in pl.range(256):
                next_count = prefix_count + histogram[bin_id]
                if found == 0 and next_count >= rank:
                    chosen = bin_id
                    previous = prefix_count
                    found = 1
                prefix_count = next_count
            rank = rank - previous
            cutoff = pl.cast(cutoff | (pl.cast(chosen, pl.UINT32) << shift), pl.UINT32)
        strict_count = pl.cast(0, pl.INDEX)
        for index in pl.range(blocks):
            if pl.tile.read(keys, [index]) > cutoff:
                strict_count = strict_count + 1
        equal_budget = selected - strict_count
        cursor = pl.cast(0, pl.INDEX)
        for index in pl.range(blocks):
            scalar_key = pl.tile.read(keys, [index])
            if scalar_key > cutoff or (scalar_key == cutoff and equal_budget > 0):
                pl.tile.write(result, [0, cursor], pl.cast(index, pl.INT32))
                cursor = cursor + 1
                if scalar_key == cutoff:
                    equal_budget = equal_budget - 1
    else:
        for index in pl.range(selected):
            pl.tile.write(result, [0, index], pl.cast(index, pl.INT32))
    pl.store(pl.set_validshape(result, 1, capacity), [token, 0], output)
    if token == 0:
        for row in pl.range(pl.tensor.dim(counts, 0)):
            count = pl.cast(0, pl.INT32)
            if row < active:
                row_visible = pl.min(pl.max(pl.read(lengths, [row]), 0), positions)
                row_blocks = (row_visible + 7) // 8
                count = pl.cast(pl.min(pl.min(row_blocks, capacity), 2048), pl.INT32)
            pl.write(counts, [row], count)
    return output, counts


@pl.jit
def l2_index_pool_select_radix(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    ids: pl.Out[pl.Tensor],
    counts: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    packed: pl.constexpr = False,
):
    """Compile the radix candidate for dense scores or packed ordered block maxima."""
    with pl.spmd(pl.tensor.dim(ids, 0), name_hint="pool_select_radix"):
        ids, counts = _index_pool_select_radix(scores, lengths, ids, counts, active, packed)
    return ids, counts


@pl.jit.inline(auto_scope=False)
def _publish_pool_rows(
    lengths: pl.Tensor,
    ids: pl.Tensor,
    counts: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    may_truncate: pl.constexpr,
):
    """Publish counts, all complete rows, and the padding beyond each ranked prefix."""
    rows = pl.tensor.dim(ids, 0)
    capacity = pl.tensor.dim(ids, 1)
    limit = pl.cast(pl.min(capacity, CANDIDATE_TOPK_BLOCKS) * CANDIDATE_BLOCK_SIZE, pl.INT32)
    row_lengths = pl.reshape(lengths, [1, rows])
    row_counts = pl.reshape(counts, [1, rows])
    workers = pl.max(1, pl.min(rows, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="idx_publish_pool_rows"):
        worker = pl.tile.get_block_idx()
        lanes = pl.tile.arange(0, [1, 256], dtype=pl.INT32)
        pl.system.cacheinvalid()
        for row in pl.range(worker, rows, workers):
            length = pl.cast(0, pl.INT32)
            if row < active:
                length = pl.cast(pl.max(0, pl.read(lengths, [row])), pl.INT32)
            count = pl.cast((pl.min(length, limit) + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE, pl.INT32)
            first = pl.cast(0, pl.INDEX)
            if may_truncate:
                if length > limit:
                    first = pl.cast(count, pl.INDEX)
            for begin in pl.range(first, capacity, 256):
                blocks = pl.add(lanes, pl.cast(begin, pl.INT32))
                present = pl.tile.cmps(blocks, count, cmp_type=2)
                selected = pl.tile.select(present, blocks, -1)
                pl.store(pl.set_validshape(selected, 1, pl.min(256, capacity - begin)), [row, begin], ids)
        for begin in pl.range(worker * 16, rows, workers * 16):
            width = pl.min(16, rows - begin)
            visible = pl.load(row_lengths, [0, begin], [1, 16], valid_shape=[1, width])
            bounded = pl.minimum(pl.maximum(pl.tile.fillpad(visible), 0), limit)
            count_tile = pl.shrs(pl.add(bounded, CANDIDATE_BLOCK_SIZE - 1), 3)
            row_ids = pl.add(pl.tile.arange(0, [1, 16], dtype=pl.INT32), pl.cast(begin, pl.INT32))
            active_counts = pl.tile.select(pl.tile.cmps(row_ids, active, cmp_type=2), count_tile, 0)
            pl.store(pl.set_validshape(active_counts, 1, width), [0, begin], row_counts)


@pl.jit.inline(auto_scope=False)
def deepseek_select_pool(
    block_scores: pl.Tensor,
    token_lengths: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    active = pl.cast(num_tokens, pl.INT64)
    with pl.spmd(64, name_hint="qli_deepseek_pool_select"):
        pool_ids = _rank_truncated_pool(block_scores, token_lengths, pool_ids, POOL, active)
    _publish_pool_rows(token_lengths, pool_ids, pool_counts, num_tokens, True)


@pl.jit.inline(auto_scope=False)
def _select_qli_attention(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    raw_weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    sorted_index: pl.constexpr,
):
    tokens = pl.tensor.dim(query, 0)
    active = pl.cast(num_tokens, pl.INT32)
    page_rows = pl.tensor.dim(key, 1)
    capacity = pl.tensor.dim(table, 1) * page_rows
    width = (capacity + 255) // 256 * 256
    scores = pl.create_tensor([tokens, width], dtype=pl.BF16)
    score_paged(
        query, query_scale, raw_weights, key, key_scale, table,
        request_ids, lengths, metadata, scores, active, scores, False,
    )
    deepseek_select_attention(scores, lengths, table, request_ids, output, active, page_rows, sorted_index)


@pl.jit.inline(auto_scope=False)
def select_qli(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    raw_weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Tensor,
    output: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    candidates: pl.constexpr = False,
    sorted_index: pl.constexpr = False,
):
    if candidates:
        tokens = pl.tensor.dim(query, 0)
        active = pl.cast(num_tokens, pl.INT32)
        page_rows = pl.tensor.dim(key, 1)
        capacity = pl.tensor.dim(table, 1) * page_rows
        width = (capacity + 255) // 256 * 256
        scores = pl.create_tensor([tokens, width], dtype=pl.BF16)
        keep = pl.min(pl.tensor.dim(pool_ids, 1), CANDIDATE_TOPK_BLOCKS)
        if capacity <= keep * CANDIDATE_BLOCK_SIZE:
            _publish_pool_rows(lengths, pool_ids, pool_counts, active, False)
            score_paged(
                query, query_scale, raw_weights, key, key_scale, table,
                request_ids, lengths, metadata, scores, active, scores, False,
            )
            deepseek_select_attention(
                scores, lengths, table, request_ids, output, active, page_rows, sorted_index,
            )
        else:
            block_width = pl.max(2048, ((capacity + 7) // 8 + 511) // 512 * 512)
            block_scores = pl.create_tensor([tokens, block_width], dtype=pl.BF16)
            score_paged(
                query, query_scale, raw_weights, key, key_scale, table,
                request_ids, lengths, metadata, scores, active, block_scores, True,
            )
            deepseek_select_attention(
                scores, lengths, table, request_ids, output, active, page_rows, sorted_index,
            )
            deepseek_select_pool(
                block_scores, lengths, pool_ids, pool_counts, active,
            )
    else:
        _select_qli_attention(
            query, query_scale, raw_weights, key, key_scale, table,
            request_ids, lengths, metadata, output, num_tokens, sorted_index,
        )


@pl.jit.inline(auto_scope=False)
def decode_c2a_indexer(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    projection_payload: pl.Tensor,
    projection_scales: pl.Tensor,
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, (INDEX_DIM // 2)], pl.UINT8],
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, (INDEX_DIM // INDEX_CACHE_GROUP)], pl.FP8E8M0],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    metadata: pl.Tensor,
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Publish C2A keys and select long histories through the shared MX scorer."""
    tokens = pl.tensor.dim(latent, 0)
    projected_key = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    project_index_key(latent, index_wk, projected_key, num_tokens, max_workers=32)
    publish_index_rows(
        projected_key, index_norm_weight, compressed_rope_cos, compressed_rope_sin, compressed_slots,
        index_cache, index_cache_scale, num_tokens,
    )
    query, query_scale, raw_weights = c1a_index(
        x,
        index_wq_b, index_wq_b_scale, index_weights_proj,
        rope_cos, rope_sin,
        num_tokens,
        projection_payload, projection_scales,
    )
    _select_qli_attention(
        query, query_scale, raw_weights, index_cache, index_cache_scale,
        index_block_table, token_to_req_indices, compressed_lens, metadata,
        topk_indices, num_tokens, False,
    )
    return topk_indices


@pl.jit
def qli_validation(
    query: pl.Tensor[[T_DYN, 2048], pl.UINT8],
    query_scale: pl.Tensor[[T_DYN, 128], pl.FP8E8M0],
    raw_weights: pl.Tensor[[T_DYN, 32], pl.BF16],
    key: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, 64], pl.UINT8],
    key_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, 4], pl.FP8E8M0],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    physical: pl.InOut[pl.Tensor[[T_DYN, 512], pl.INT32]],
    pool_ids: pl.InOut[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    pool_counts: pl.InOut[pl.Tensor[[T_DYN], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
    candidates: pl.constexpr,
    sorted_index: pl.constexpr,
):
    query.bind_dynamic(0, T_DYN)
    key.bind_dynamic(0, INDEX_BLOCKS_DYN)
    key.bind_dynamic(1, CACHE_ROWS_DYN)
    table.bind_dynamic(0, B_DYN)
    table.bind_dynamic(1, TABLE_DYN)
    pool_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    metadata = prepare_score_metadata(request_ids, lengths, num_tokens)
    select_qli(
        query, query_scale, raw_weights, key, key_scale, table, request_ids, lengths, metadata,
        physical, pool_ids, pool_counts, num_tokens, candidates, sorted_index,
    )
    return physical


import numpy as np
import torch
from qkv_proj_rope import golden_rope_tail, golden_rope_interleave
from quant import dequantize_mxfp4_cache, golden_index_query_fp4
from gemm import golden_mxfp8_linear_grouped_sum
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


def golden_select(scores, lengths, keep=512, sorted_index=False, num_tokens=None):
    values = scores.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
    active = len(values) if num_tokens is None else max(0, min(len(values), int(num_tokens)))
    result = np.full((len(values), keep), -1, dtype=np.int32)
    for row in range(active):
        length = max(0, min(int(lengths[row]), values.shape[1]))
        result[row] = _select_row(values[row, :length], keep, sorted_index)
    return torch.from_numpy(result)


def golden_select_qli(scores, physical, lengths, *, pool_capacity=0, sorted_index=False, num_tokens=None):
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
    keep = min(2048, pool_capacity)
    pool = torch.full((tokens, pool_capacity), -1, dtype=torch.int32)
    counts = torch.zeros(tokens, dtype=torch.int32)
    if keep and width:
        block_width = max(2048, ((width + 7) // 8 + 511) // 512 * 512)
        values = scores.to(torch.bfloat16).clone()
        columns = torch.arange(width)
        values.masked_fill_(columns[None, :] >= visible[:, None], -torch.inf)
        values = torch.nn.functional.pad(values, (0, block_width * 8 - width), value=-torch.inf)
        block_scores = values.reshape(tokens, block_width, 8).amax(dim=-1)
        block_scores.clamp_max_(torch.finfo(torch.bfloat16).max)
        valid_blocks = (visible + 7) // 8
        nonempty = valid_blocks > 0
        rows = torch.arange(tokens)[nonempty]
        last = valid_blocks[nonempty] - 1
        newest = block_scores[rows, last]
        block_scores[rows, last] = torch.where(newest.isnan(), newest, torch.inf)
        pool[:, :keep] = golden_select(block_scores, valid_blocks, keep, True, active)
        counts = valid_blocks.clamp_max(keep).to(torch.int32)
    return selected, pool, counts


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
                return False, f"{pool_name}: E2M1 sign changed in {count} byte(s)"
        low_distance = ((a & 7) - (e & 7)).abs()
        high_distance = (((a >> 4) & 7) - ((e >> 4) & 7)).abs()
        invalid = (low_distance > 1) | (high_distance > 1)
        if bool(invalid.any()):
            return False, f"{pool_name}: E2M1 magnitude skips a level in {int(invalid.sum())} byte(s)"
        return True, ""

    return compare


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


def golden_c1a_index_scores(a, qr, index_payload, index_scale):
    """Rebuild the per-token index scores and the physical row behind every logical column."""
    from qkv_proj_rope import golden_rope_interleave as rope_interleave
    from quant import dequantize_mxfp4_cache, unpack_bf16_nz, unpack_fp8_nz

    x = a["x"]
    lengths = a["compressed_lens"]
    heads = a["index_weights_proj"].shape[-1]
    iq = golden_mxfp8_linear_grouped_sum(
        qr, unpack_fp8_nz(a["index_wq_b"]), a["index_wq_b_scale"], output_dtype=torch.float32,
    )
    if iq.shape[-1] % heads:
        raise RuntimeError(f"index query width {iq.shape[-1]} is not divisible by {heads} heads")
    dim = iq.shape[-1] // heads
    rd = a["rope_cos"].shape[-1] * 2
    iq = iq.unflatten(-1, (heads, dim))
    iq = torch.cat((iq[..., :-rd], rope_interleave(iq[..., -rd:], a["rope_cos"], a["rope_sin"])), -1)
    iq = golden_index_query_fp4(iq)
    keys = dequantize_mxfp4_cache(index_payload, index_scale, 32, "e8m0").to(x.dtype).flatten(0, 1)[:, 0]
    # The device scales the projected head weight in FP32 and rounds it once to BF16.
    weight = ((x).float() @ unpack_bf16_nz(a["index_weights_proj"]).float()).to(torch.bfloat16).float() * (dim * heads) ** -0.5
    weight = weight.to(torch.bfloat16).float()
    return _golden_paged_index_scores(iq, weight, keys, a["index_block_table"], a["request_ids"], lengths, page_rows=index_payload.shape[1])


def golden_pool_index_scores(scores, physical, pool_block_ids, pool_block_counts):
    """Pack dense logical scores into the Reindex block-pool score layout."""
    tokens, dense_width = scores.shape
    capacity = pool_block_ids.shape[-1]
    compact_width = capacity * FLASH.candidate_block_size
    compact_scores = torch.full((tokens, compact_width), -torch.inf, dtype=scores.dtype)
    compact_physical = torch.full((tokens, compact_width), -1, dtype=physical.dtype)
    for token in range(tokens):
        count = max(0, min(int(pool_block_counts[token]), capacity))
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


def golden_c1a_index_topk(scores, physical, lengths, pool_block_counts=None):
    """Select finite TopK rows with stable ties in logical-position order."""
    topk = torch.full((scores.shape[0], INDEX_TOPK), -1, dtype=torch.int32)
    for token in range(scores.shape[0]):
        if pool_block_counts is None:
            count = min(int(lengths[token]), scores.shape[-1])
        else:
            count = min(int(pool_block_counts[token]) * FLASH.candidate_block_size, scores.shape[-1])
        chosen = torch.argsort(scores[token, :count], descending=True, stable=True)[:INDEX_TOPK]
        chosen = chosen[torch.isfinite(scores[token, chosen])].sort().values
        topk[token, :chosen.numel()] = physical[token, chosen].int()
    return topk


def golden_c2a_index(t, qr, index_cache, index_cache_scale):
    """Score and select C2A paged history with BF16 head reduction."""
    from quant import unpack_bf16_nz, unpack_fp8_nz

    x = t["x"]
    index_dim = t["index_norm_weight"].numel()
    index_heads = t["index_weights_proj"].shape[-1]
    index_values = dequantize_mxfp4_cache(index_cache, index_cache_scale, INDEX_CACHE_GROUP, "e8m0").flatten(0, -2)
    # Keep the index-query projection and RoPE in FP32.
    index_q = golden_mxfp8_linear_grouped_sum(
        qr, unpack_fp8_nz(t["index_wq_b"]), t["index_wq_b_scale"], output_dtype=torch.float32,
    )
    index_q = index_q.unflatten(-1, (index_heads, index_dim))
    index_q = golden_rope_tail(index_q, t["rope_cos"], t["rope_sin"])
    index_q = golden_index_query_fp4(index_q)
    head_weights = ((x).float() @ unpack_bf16_nz(t["index_weights_proj"]).float()).to(torch.bfloat16).float()
    head_weights = (head_weights * (index_dim * index_heads) ** -0.5).to(torch.bfloat16).float()
    lens = t["compressed_lens"].long()
    keys = index_values.to(torch.bfloat16)
    scores, physical_rows = _golden_paged_index_scores(
        index_q, head_weights, keys, t["index_block_table"], t["token_to_req_indices"], lens, page_rows=index_cache.shape[1],
    )
    selected, _, _ = golden_select_qli(
        scores, physical_rows, lens, num_tokens=t.get("num_tokens"),
    )
    return selected


__all__ = [
    "c1a_index",
    "decode_c2a_indexer",
    "prepare_score_metadata",
    "select_qli",
    "golden_select_qli",
    "golden_c2a_index",
    "golden_c1a_index_scores",
    "golden_pool_index_scores",
    "golden_c1a_index_topk",
    "score_select_reindex",
]


def index_pool_block_capacity(score_width: int) -> int:
    """Return the aligned compact-pool capacity for one score row."""
    if score_width < 0:
        raise ValueError(f"score_width must be nonnegative, got {score_width}")
    block_size = FLASH.candidate_block_size
    blocks = max(1, (score_width + block_size - 1) // block_size)
    aligned = (blocks + 31) // 32 * 32
    return min(FLASH.candidate_topk_blocks, aligned)


def golden_qli(tensors, *, candidates, sorted_index):
    """Score original model rows, row-major UE8M0 scales, and raw BF16 head weights."""
    from quant import dequantize_mxfp4_cache

    query = tensors["query"].reshape(-1, 32, 64)
    scales = tensors["query_scale"].reshape(-1, 32, 4)
    query = dequantize_mxfp4_cache(query, scales, 32, "e8m0")
    keys = dequantize_mxfp4_cache(tensors["key"], tensors["key_scale"], 32, "e8m0")
    keys = keys.reshape(-1, 128)
    weights = (tensors["raw_weights"].float() / 64).bfloat16()
    tokens = query.shape[0]
    page_rows = tensors["key"].shape[1]
    width = tensors["table"].shape[1] * page_rows
    scores = torch.full((tokens, width), -torch.inf, dtype=torch.bfloat16)
    physical = torch.full((tokens, width), -1, dtype=torch.int64)
    active = int(tensors["num_tokens"])
    visible = tensors["lengths"].long().clone()
    visible[active:] = 0
    for row in range(active):
        length = int(visible[row])
        if length == 0:
            continue
        request = int(tensors["request_ids"][row])
        logical = torch.arange(length)
        pages = tensors["table"][request, logical // page_rows].long()
        addresses = pages * page_rows + logical % page_rows
        dots = (query[row].float() @ keys[addresses].float().T).bfloat16().relu()
        total = torch.zeros(length, dtype=torch.bfloat16)
        for head in range(32):
            total = (dots[head].double() * weights[row, head].double() + total.double()).bfloat16()
        scores[row, :length] = total
        physical[row, :length] = addresses
    selected, pool, counts = golden_select_qli(
        scores, physical, visible, pool_capacity=tensors["pool_ids"].shape[1] if candidates else 0,
        sorted_index=sorted_index, num_tokens=active,
    )
    tensors["physical"][:] = selected
    if candidates:
        tensors["pool_ids"][:] = pool
        tensors["pool_counts"][:] = counts


def build_validation_specs(batch=2, sequence=2, kv_length=16513, seed=17, page_rows=128):
    from golden import ScalarSpec, TensorSpec

    if min(batch, sequence, kv_length) <= 0:
        raise ValueError("batch, sequence, and kv_length must be positive")
    if kv_length > 2 * 1024 * 1024:
        raise ValueError("kv_length exceeds the native selection limit of 2,097,152 tokens")
    if page_rows not in (64, 128):
        raise ValueError("page_rows must be 64 or 128")
    generator = torch.Generator().manual_seed(seed)
    tokens = batch * sequence
    pages = (kv_length + page_rows - 1) // page_rows
    query = torch.randint(0, 256, (tokens, 2048), dtype=torch.uint8, generator=generator)
    key = torch.randint(0, 256, (batch * pages, page_rows, 1, 64), dtype=torch.uint8, generator=generator)
    table = torch.randperm(batch * pages, generator=generator).reshape(batch, pages).to(torch.int32)
    request_ids = torch.arange(batch, dtype=torch.int32).repeat_interleave(sequence)
    lengths = torch.full((tokens,), kv_length, dtype=torch.int32)
    if tokens >= 4:
        lengths[:3] = torch.tensor([0, min(511, kv_length), min(512, kv_length)])
    values = {
        "query": query,
        "query_scale": torch.randint(125, 130, (tokens, 128), dtype=torch.uint8, generator=generator).view(torch.float8_e8m0fnu),
        "raw_weights": (torch.randn((tokens, 32), generator=generator) * 8).bfloat16(),
        "key": key,
        "key_scale": torch.randint(125, 130, (batch * pages, page_rows, 1, 4), dtype=torch.uint8, generator=generator).view(torch.float8_e8m0fnu),
        "table": table, "request_ids": request_ids, "lengths": lengths,
    }
    # Repeat the full-history row as an inactive, nonempty tail.
    order = torch.cat((torch.arange(tokens - 1, -1, -1), torch.tensor([tokens - 1])))
    for name in ["query", "query_scale", "raw_weights", "request_ids", "lengths"]:
        value = values[name]
        if value.dtype == torch.float8_e8m0fnu:
            values[name] = value.view(torch.uint8)[order].view(value.dtype)
        else:
            values[name] = value[order]
    specs = [TensorSpec(name, list(value.shape), value.dtype, init_value=lambda value=value: value.clone())
             for name, value in values.items()]
    blocks = (pages * page_rows + 7) // 8
    capacity = min(2048, max(32, (blocks + 31) // 32 * 32))
    rows = tokens + 1
    for name, shape in [("physical", [rows, 512]), ("pool_ids", [rows, capacity]), ("pool_counts", [rows])]:
        specs.append(TensorSpec(name, shape, torch.int32, init_value=lambda shape=shape: torch.full(shape, -777, dtype=torch.int32)))
    specs.append(ScalarSpec("num_tokens", torch.int32, tokens, compile_runtime=True))
    return specs


if __name__ == "__main__":
    import argparse
    from functools import partial
    from golden import run

    parser = argparse.ArgumentParser(description="Paged Lightning Indexer precision validation")
    parser.add_argument("--device", "-d", type=int, default=0)
    parser.add_argument("--batch", type=int, help="Default: 2")
    parser.add_argument("--sequence", type=int, help="Default: 2")
    parser.add_argument("--kv-length", type=int, help="Default: 65,537 with candidates, 16,513 without")
    parser.add_argument("--page-rows", type=int, choices=[64, 128])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    parser.add_argument("--candidates", choices=["both", "on", "off"], default="both")
    parser.add_argument("--sorted-index", choices=["both", "on", "off"], default="both")
    parser.add_argument("--enable-chip-swimlane", type=int, default=0, choices=range(5))
    args = parser.parse_args()
    replay = bool(args.golden_data or args.runtime_dir)
    if replay and (args.candidates == "both" or args.sorted_index == "both"):
        parser.error("Replay requires explicit --candidates on/off and --sorted-index on/off")
    if args.golden_data:
        saved_key = torch.load(Path(args.golden_data) / "in" / "key.pt", map_location="meta", weights_only=True, mmap=True)
        saved_rows = saved_key.shape[1]
        if saved_rows not in (64, 128):
            parser.error(f"Unsupported saved key page height: {saved_rows}")
        if args.page_rows is not None and args.page_rows != saved_rows:
            parser.error(f"Saved key uses {saved_rows} rows per page, requested {args.page_rows}")
        page_modes = [saved_rows]
    elif args.page_rows is not None:
        page_modes = [args.page_rows]
    else:
        page_modes = [128] if replay else [128, 64]
    candidate_modes = [False, True] if args.candidates == "both" else [args.candidates == "on"]
    sort_modes = [False, True] if args.sorted_index == "both" else [args.sorted_index == "on"]
    batch = 2 if args.batch is None else args.batch
    sequence = 2 if args.sequence is None else args.sequence
    cases = [(page, batch, sequence, args.kv_length, candidate_modes, sort_modes) for page in page_modes]
    if not replay and not args.compile_only and args.batch is None and args.sequence is None and args.kv_length is None:
        if True in candidate_modes:
            # One active row and one inactive row at each pool-selection boundary.
            retention = CANDIDATE_TOPK_BLOCKS * CANDIDATE_BLOCK_SIZE
            for history in (513, retention, retention + 1):
                cases.append((page_modes[0], 1, 1, history, [True], [sort_modes[0]]))
        if False in candidate_modes and False in sort_modes:
            # First active-row count above the small metadata scan's shared-memory budget.
            cases.append((page_modes[0], 3, 329, 513, [False], [False]))
    for page_rows, batch, sequence, history, pools, sorts in cases:
        for candidates in pools:
            for sorted_index in sorts:
                mode = f"candidates={int(candidates)} sorted_index={int(sorted_index)}"
                if args.runtime_dir:
                    marker = Path(args.runtime_dir) / "qli_validation.mode"
                    if not marker.is_file():
                        parser.error("Missing QLI validation mode in runtime directory; recompile the artifact")
                    compiled_mode = marker.read_text().strip()
                    if compiled_mode != mode:
                        parser.error(f"Compiled QLI mode is '{compiled_mode}', requested '{mode}'")
                kv_length = history if history is not None else (65537 if candidates else 16513)
                workload = "saved inputs" if args.golden_data else f"shape={batch}x{sequence} kv={kv_length}"
                print(f"QLI page_rows={page_rows} candidates={candidates} sorted_index={sorted_index} {workload}", flush=True)
                result = run(
                    a5_default_runtime="host_build_graph",
                    fn=qli_validation.specialize(num_tokens=pl.RUNTIME, candidates=candidates, sorted_index=sorted_index),
                    specs=build_validation_specs(batch, sequence, kv_length, args.seed, page_rows),
                    golden_fn=partial(golden_qli, candidates=candidates, sorted_index=sorted_index),
                    compile_only=args.compile_only,
                    save_data=args.save_data,
                    golden_data=args.golden_data,
                    runtime_dir=args.runtime_dir,
                    config=dict(backend_type="a5", execution_mode=False, device_id=args.device,
                                enable_chip_swimlane=args.enable_chip_swimlane),
                    rtol=0,
                    atol=0,
                )
                if not args.runtime_dir and result.work_dir is not None:
                    (result.work_dir / "qli_validation.mode").write_text(mode + "\n")
                if not result.passed:
                    raise SystemExit(result.error or 1)
