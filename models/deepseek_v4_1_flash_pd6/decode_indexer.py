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
    TABLE_DYN, T_DYN,
)


# model config
D = FLASH.hidden_size
HEAD_DIM = FLASH.head_dim
INDEX_H = FLASH.index_n_heads
INDEX_DIM = FLASH.index_head_dim
INDEX_TOPK = FLASH.index_topk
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


from lightning_indexer import (
    ATTENTION, POOL, LI_SOURCE, LI_INCLUDES,
    prepare_score_metadata, score_paged,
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
    row_groups = (num_tokens + INDEX_KEY_ROW_TILE - 1) // INDEX_KEY_ROW_TILE
    workers = pl.max(1, pl.min(row_groups, pl.system.available_aiv_count()))
    page_rows = pl.tensor.dim(cache, 1)
    cache_rows = pl.tensor.dim(cache, 0) * page_rows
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
                    if (slot // page_rows) % workers == worker:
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
    reduce_workers = pl.max(1, pl.min((num_tokens + 15) // 16, pl.min(8, pl.system.available_aiv_count())))
    with pl.spmd(reduce_workers, name_hint="reduce_idx_w"):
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
    table: pl.Tensor,
    request_ids: pl.Tensor,
    indices: pl.Out[pl.Tensor],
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
    workers = pl.max(1, pl.min(pl.tensor.dim(scores, 0), pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="qli_deepseek_attention_select"):
        _deepseek_select(
            scores, lengths, table, request_ids, physical,
            ATTENTION, active, native_sorted, page_rows,
        )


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
    workers = pl.max(1, pl.min(pl.tensor.dim(block_scores, 0), pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="qli_deepseek_pool_select"):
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
    query: pl.Tensor,
    query_scale: pl.Tensor,
    raw_weights: pl.Tensor,
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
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
) -> None:
    query.bind_dynamic(0, T_DYN)
    key.bind_dynamic(0, INDEX_BLOCKS_DYN)
    key.bind_dynamic(1, CACHE_ROWS_DYN)
    table.bind_dynamic(0, B_DYN)
    table.bind_dynamic(1, TABLE_DYN)
    pool_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    bucket = pl.cast(num_tokens, pl.UINT64) * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(query, 0), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(table, 1), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(pool_ids, 1), pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    metadata = prepare_score_metadata(request_ids, lengths, num_tokens)
    select_qli(
        query, query_scale, raw_weights, key, key_scale, table, request_ids, lengths, metadata,
        physical, pool_ids, pool_counts, num_tokens, candidates, sorted_index,
    )


import numpy as np
import torch
from qkv_proj_rope import golden_rope_tail, golden_rope_interleave
from quant import dequantize_mxfp4_cache, golden_index_query_fp4
from gemm import golden_mxfp8_linear_grouped_sum
from models.deepseek_v4_1_flash.rmsnorm import golden_rms_norm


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


def golden_c1a_index_scores(a, qr, index_payload, index_scale, *, qa_scale_alg=0):
    """Rebuild the per-token index scores and the physical row behind every logical column."""
    from qkv_proj_rope import golden_rope_interleave as rope_interleave
    from quant import dequantize_mxfp4_cache, unpack_bf16_nz, unpack_fp8_nz

    x = a["x"]
    lengths = a["compressed_lens"]
    heads = a["index_weights_proj"].shape[-1]
    iq = golden_mxfp8_linear_grouped_sum(
        qr, unpack_fp8_nz(a["index_wq_b"]), a["index_wq_b_scale"],
        output_dtype=torch.bfloat16 if qa_scale_alg else torch.float32, scale_alg=qa_scale_alg,
    )
    iq = iq.float()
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


def golden_c2a_index(t, qr, index_cache, index_cache_scale, *, qa_scale_alg=0):
    """Score and select C2A paged history with BF16 head reduction."""
    from quant import unpack_bf16_nz, unpack_fp8_nz

    x = t["x"]
    index_dim = t["index_norm_weight"].numel()
    index_heads = t["index_weights_proj"].shape[-1]
    index_values = dequantize_mxfp4_cache(index_cache, index_cache_scale, INDEX_CACHE_GROUP, "e8m0").flatten(0, -2)
    # Keep the index-query projection and RoPE in FP32.
    index_q = golden_mxfp8_linear_grouped_sum(
        qr, unpack_fp8_nz(t["index_wq_b"]), t["index_wq_b_scale"],
        output_dtype=torch.bfloat16 if qa_scale_alg else torch.float32, scale_alg=qa_scale_alg,
    )
    index_q = index_q.float()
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
    "decode_c2a_indexer",
    "prepare_score_metadata",
    "select_qli",
    "golden_select_qli",
    "golden_c2a_index",
    "golden_c1a_index_scores",
    "golden_pool_index_scores",
    "golden_c1a_index_topk",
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
