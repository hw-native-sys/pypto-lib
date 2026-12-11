# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim

"""Packed V4.1 decode QKV MIX kernel for a 256-row A5 tile."""

from __future__ import annotations

import pypto.language as pl

from config import FLASH as M
from rmsnorm import EPS

D = M.hidden_size

HEAD_DIM = M.head_dim

Q_LORA = M.q_lora_rank


WINDOW_HEAD_DIM = 512

WINDOW_ROW_TILE = 8

DOWN_WIDTH = Q_LORA + HEAD_DIM
CACHE_BYTES = 528
PAGE_ROWS = 128
DOWN_SCALE_OFFSET = DOWN_WIDTH * D
UP_OFFSET = DOWN_SCALE_OFFSET + DOWN_WIDTH * (D // 32)
DOWN_DONE = 9
WEIGHT_RING_RETIRED = 11
QUERY_READY = 10
QUERY_FIRST_READY = 13
FIRST_K = 256
UP_N_TILE = 256
UP_K_TILE = 128
UP_BANKS = 2
QKV_CLUSTERS = 32
QKV_TILE_ROWS = 256
Q_ROWS_PER_WORKER = 8
Q_NZ_PITCH = Q_ROWS_PER_WORKER + 1
Q_SCALE_BAND_ROWS = 16
UP_WEIGHT_BYTES = UP_N_TILE * 2 * UP_K_TILE
DOWN_N_TILE = 112
DOWN_LANE_ROWS = DOWN_N_TILE // 2
DOWN_K_TILE = 256
Q_PANELS = Q_LORA // (2 * UP_K_TILE)


@pl.jit.inline(auto_scope=False)
def _q_transform_panel(
    source: pl.Tile[[Q_ROWS_PER_WORKER * Q_LORA], pl.BF16, pl.Mem.Vec],
    gamma: pl.Tile[[Q_LORA], pl.BF16, pl.Mem.Vec],
    inverse_rows: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    quant_words: pl.Tile[[Q_NZ_PITCH * Q_LORA // 4], pl.UINT32, pl.Mem.Vec],
    begin: pl.constexpr,
    extent: pl.constexpr,
    panel_scales: pl.Tile[[Q_ROWS_PER_WORKER * (extent // 64)], pl.UINT16, pl.Mem.Vec],  # noqa: F821
):
    active = Q_ROWS_PER_WORKER
    with pl.reg_scope(auto_sync=begin == 0):
        if begin == 0:
            full = pl.reg.full_mask(lanes=64)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            variances = zero
            for row in pl.hardware_loop(active):
                row_offset = row * Q_LORA
                sum0 = zero
                sum1 = zero
                sum2 = zero
                sum3 = zero
                for chunk in pl.hardware_loop(Q_LORA // 256):
                    column = row_offset + chunk * 256
                    x0 = pl.reg.convert(pl.reg.load(source, column, lanes=64), dtype=pl.FP32)
                    x1 = pl.reg.convert(pl.reg.load(source, column + 64, lanes=64), dtype=pl.FP32)
                    x2 = pl.reg.convert(pl.reg.load(source, column + 128, lanes=64), dtype=pl.FP32)
                    x3 = pl.reg.convert(pl.reg.load(source, column + 192, lanes=64), dtype=pl.FP32)
                    sum0 = pl.reg.mula(sum0, x0, x0, full)
                    sum1 = pl.reg.mula(sum1, x1, x1, full)
                    sum2 = pl.reg.mula(sum2, x2, x2, full)
                    sum3 = pl.reg.mula(sum3, x3, x3, full)
                total_vector = pl.reg.add(pl.reg.add(pl.reg.add(sum0, sum1, full), sum2, full), sum3, full)
                total = pl.reg.reduce_sum(total_vector, full, reassoc=True)
                total_all = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
                variance = pl.reg.muls(total_all, 1.0 / Q_LORA, full)
                row_slot = pl.reg.compares(lane, pl.cast(row, pl.UINT32), full, predicate="eq")
                variances = pl.reg.select(row_slot, variance, variances)

            correction_full = pl.reg.full_mask(lanes=64)
            # Correct the reciprocal square root for all active rows together.
            active_mask = pl.reg.active_mask(active, lanes=64)
            one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
            half = pl.reg.broadcast(0.5, lanes=64, dtype=pl.FP32)
            three_halves = pl.reg.broadcast(1.5, lanes=64, dtype=pl.FP32)
            adjusted = pl.reg.adds(variances, EPS, active_mask)
            reciprocal = pl.reg.div(one, adjusted, active_mask)
            root = pl.reg.sqrt(reciprocal, active_mask)
            negative_half = pl.reg.muls(adjusted, -0.5, active_mask)
            product = pl.reg.mul(negative_half, root, active_mask)
            factor = pl.reg.mula(three_halves, product, root, active_mask)
            inverses = pl.reg.mul(root, factor, active_mask)
            negative_variance = pl.reg.muls(adjusted, -1.0, active_mask)
            correction = pl.reg.mula(one, negative_variance, reciprocal, active_mask)
            negative_inverse = pl.reg.muls(inverses, -1.0, active_mask)
            error = pl.reg.mula(reciprocal, negative_inverse, inverses, active_mask)
            correction = pl.reg.mula(correction, adjusted, error, active_mask)
            correction = pl.reg.mul(correction, inverses, active_mask)
            inverses = pl.reg.mula(inverses, correction, half, active_mask)
            variance_bits = pl.reg.interpret_cast(adjusted, dtype=pl.UINT32)
            is_infinite = pl.reg.compares(variance_bits, 0x7F800000, active_mask, predicate="eq")
            is_zero = pl.reg.compares(variance_bits, 0, active_mask, predicate="eq")
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            infinity_bits = pl.reg.broadcast(0x7F800000, lanes=64, dtype=pl.UINT32)
            infinity = pl.reg.interpret_cast(infinity_bits, dtype=pl.FP32)
            inverses = pl.reg.select(is_infinite, zero, inverses)
            inverses = pl.reg.select(is_zero, infinity, inverses)

            inverses = pl.reg.muls(inverses, 2.0, active_mask)
            _inverses_written = pl.reg.store(inverse_rows, 0, inverses, correction_full)
        else:
            inverses = pl.reg.load(inverse_rows, 0, lanes=64)

        if begin != 0:
            pl.reg.mem_bar("VLD_VST")

        quant_full = pl.reg.full_mask(lanes=64)
        quant_wide_mask = pl.reg.full_mask(lanes=256)
        magnitude_mask = pl.reg.broadcast(0x7FFF, lanes=256, dtype=pl.UINT16)
        quant_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT16)
        pair_mask = pl.reg.full_mask(lanes=8)
        first_lane = pl.reg.shift_lefts(quant_lane, 4, quant_full)
        second_lane = pl.reg.adds(first_lane, 8, quant_full)
        active_pairs = pl.reg.active_mask(4, lanes=64)
        for row in pl.hardware_loop(active):
            if begin == 0:
                inverse_index = pl.reg.broadcast(pl.cast(row, pl.UINT32), lanes=64, dtype=pl.UINT32)
                row_inverse = pl.reg.gather_lanes(inverses, inverse_index)
                inverse_wide = pl.reg.broadcast(pl.reg.reduce_max(row_inverse, pl.reg.active_mask(1, lanes=64)), lanes=256, dtype=pl.FP32)
            else:
                row_inverse_scalar = pl.reg.load(inverse_rows, row, lanes=1)
                inverse_wide = pl.reg.broadcast(row_inverse_scalar, lanes=256, dtype=pl.FP32)
            for chunk in pl.hardware_loop(extent // 256):
                column = begin + chunk * 256
                gain = pl.reg.convert(pl.reg.load(gamma, column, lanes=256), dtype=pl.FP32)
                value = pl.reg.convert(pl.reg.load(source, row * Q_LORA + column, lanes=256), dtype=pl.FP32)
                normalized = pl.reg.mul(pl.reg.mul(value, inverse_wide, quant_wide_mask), gain, quant_wide_mask)
                quant_input = pl.reg.convert(normalized, dtype=pl.BF16, rounding="R", saturate=True)
                # Quantize eight groups of 32 with independent shared exponents.
                input_bits = pl.reg.interpret_cast(quant_input, dtype=pl.UINT16)
                magnitude = pl.reg.bitwise_and(input_bits, magnitude_mask)
                maximum = pl.reg.reduce_max(magnitude, quant_wide_mask, group_size=32)
                # CCE keeps the exponent and reciprocal bits in UINT16.
                clamped = pl.reg.maximums(maximum, (105 << 7) + 993, pair_mask)
                exponent = pl.reg.shift_rights(pl.reg.adds(clamped, 65536 - 993, pair_mask), 7, pair_mask)
                reciprocal_bias = pl.reg.broadcast(254, lanes=8, dtype=pl.UINT16)
                inverse_code = pl.reg.sub(reciprocal_bias, exponent, pair_mask)
                inverse_bits = pl.reg.shift_lefts(inverse_code, 7, pair_mask)
                scale_bits = pl.reg.group_broadcast(inverse_bits, lanes=256)
                scale_inverse = pl.reg.interpret_cast(scale_bits, dtype=pl.BF16)
                scaled = pl.reg.mul(quant_input, scale_inverse, quant_wide_mask)
                quant_value = pl.reg.convert(scaled, dtype=pl.FP32)
                fp8 = pl.reg.convert(quant_value, dtype=pl.FP8E4M3FN, rounding="R", saturate=True)
                packed = pl.reg.interpret_cast(fp8, dtype=pl.UINT32)
                scale_offset = row * (extent // 64) + chunk * 4
                if begin == 0:
                    codes = pl.reg.group_broadcast(exponent, lanes=64)
                    first_code = pl.reg.gather_lanes(codes, first_lane)
                    second_code = pl.reg.gather_lanes(codes, second_lane)
                    pair = pl.reg.bitwise_or(first_code, pl.reg.shift_lefts(second_code, 8, quant_full))
                    _scale_pairs = pl.reg.scatter(panel_scales, quant_lane, pair, active_pairs, base_offset=scale_offset)
                else:
                    packed_scale = pl.reg.interpret_cast(
                        pl.reg.convert(exponent, dtype=pl.UINT8, saturate=False), dtype=pl.UINT16
                    )
                    scale_indices = pl.reg.index_gen(0, lanes=4, dtype=pl.UINT16)
                    _scale_pairs = pl.reg.scatter(
                        panel_scales, scale_indices, packed_scale, pl.reg.full_mask(lanes=4),
                        base_offset=scale_offset,
                    )
                # Keep the word offset affine for an aligned UB store.
                payload_offset = column // 32 * (Q_NZ_PITCH * 8) + row * 8
                _payload_written = pl.reg.store(quant_words, payload_offset, packed, block_stride=Q_NZ_PITCH)


@pl.jit.inline(auto_scope=False)
def _normalize_query(
    projected: pl.Tensor, weights: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor,
    block: pl.Scalar[pl.INDEX], down_event: pl.Scalar[pl.INT32], rows: pl.constexpr,
    query_width: pl.constexpr,
):
    """Publish the first 256 latent columns before normalizing the remainder."""
    gamma_offset = UP_OFFSET + query_width * (Q_LORA + Q_LORA // 32)
    if block < rows // Q_ROWS_PER_WORKER:
        gamma_bytes = pl.tensor.view(weights, [2 * Q_LORA], offsets=[gamma_offset])
        gamma_raw = pl.load(gamma_bytes, [0], [2 * Q_LORA], target_memory=pl.Mem.Vec)
        gamma = pl.tile.reinterpret_view(gamma_raw, pl.BF16)
        row = block * Q_ROWS_PER_WORKER
        pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
        source = pl.load(projected, [row, 0], [Q_ROWS_PER_WORKER, Q_LORA], target_memory=pl.Mem.Vec)
        inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        words = pl.create_tile([Q_NZ_PITCH * Q_LORA // 4], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
        flat_source = pl.reshape(source, [Q_ROWS_PER_WORKER * Q_LORA])
        payload_bytes = pl.reinterpret_view(words, pl.INT8, shape=[Q_LORA // 32, Q_NZ_PITCH * 32])
        packed = pl.reinterpret_view(payload_bytes, pl.FP8E4M3FN)
        payload_grid = pl.tensor.view(payload, [Q_LORA // 32, 256 * 32])
        first_scales = pl.create_tile([Q_ROWS_PER_WORKER * (FIRST_K // 64)], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        _q_transform_panel(flat_source, gamma, inverse, words, 0, FIRST_K, first_scales)
        panel_payload = pl.tile.slice(
            packed, [FIRST_K // 32, Q_NZ_PITCH * 32], [0 // 32, 0],
            valid_shape=[FIRST_K // 32, Q_ROWS_PER_WORKER * 32],
        )
        _payload = pl.store(panel_payload, [0 // 32, row * 32], payload_grid)
        scale_bytes = pl.reinterpret_view(first_scales, pl.UINT8, shape=[1, Q_ROWS_PER_WORKER * (FIRST_K // 32)])
        codes = pl.reinterpret_view(scale_bytes, pl.FP8E8M0)
        _scales = pl.store(codes, [0, 0 * 256 // 32 + row * (FIRST_K // 32)], scales)
        pl.system.set_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.MTE3)
        tail_scales = pl.create_tile([Q_ROWS_PER_WORKER * ((Q_LORA - FIRST_K) // 64)], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        _q_transform_panel(flat_source, gamma, inverse, words, FIRST_K, Q_LORA - FIRST_K, tail_scales)
        panel_payload = pl.tile.slice(
            packed, [(Q_LORA - FIRST_K) // 32, Q_NZ_PITCH * 32], [FIRST_K // 32, 0],
            valid_shape=[(Q_LORA - FIRST_K) // 32, Q_ROWS_PER_WORKER * 32],
        )
        _payload = pl.store(panel_payload, [FIRST_K // 32, row * 32], payload_grid)
        scale_bytes = pl.reinterpret_view(tail_scales, pl.UINT8, shape=[1, Q_ROWS_PER_WORKER * ((Q_LORA - FIRST_K) // 32)])
        codes = pl.reinterpret_view(scale_bytes, pl.FP8E8M0)
        _scales = pl.store(codes, [0, FIRST_K * 256 // 32 + row * ((Q_LORA - FIRST_K) // 32)], scales)
    else:
        pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
        pl.system.set_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.MTE3)


@pl.jit.inline(auto_scope=False)
def _kv_transform(
    raw: pl.Tile[[WINDOW_ROW_TILE * HEAD_DIM], pl.BF16, pl.Mem.Vec],
    gain: pl.Tile[[HEAD_DIM], pl.BF16, pl.Mem.Vec],
    rope: pl.Tile[[WINDOW_ROW_TILE * 64], pl.FP32, pl.Mem.Vec],
    output: pl.Tile[[WINDOW_ROW_TILE * 544], pl.UINT8, pl.Mem.Vec],
):
    output_pairs = pl.reinterpret_view(output, pl.UINT16, shape=[WINDOW_ROW_TILE * 272])
    # Normalize, rotate and quantize each segment in registers. Payload and
    # exponents go straight to the native 544-byte UB record.
    # Input tiles are read-only and KV payload and exponent stores target disjoint bytes.
    with pl.reg_scope(auto_sync=False):
        rows = WINDOW_ROW_TILE
        full = pl.reg.full_mask(lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        variances = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for row in pl.hardware_loop(rows):
            partials = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(4):
                left = pl.reg.convert(pl.reg.load(raw, row * WINDOW_HEAD_DIM + chunk * 64, lanes=64), dtype=pl.FP32)
                right = pl.reg.convert(pl.reg.load(raw, row * WINDOW_HEAD_DIM + 256 + chunk * 64, lanes=64), dtype=pl.FP32)
                square = pl.reg.add(pl.reg.mul(left, left, full), pl.reg.mul(right, right, full), full)
                partial = pl.reg.reduce_sum(square, full, reassoc=True)
                partial = pl.reg.broadcast(partial, lanes=64, dtype=pl.FP32)
                slot_index = pl.cast(chunk, pl.UINT32)
                slot = pl.reg.compares(lane, slot_index, full, predicate="eq")
                partials = pl.reg.select(slot, partial, partials)
            partial_mask = pl.reg.active_mask(4, lanes=64)
            total = pl.reg.reduce_sum(partials, partial_mask, reassoc=True)
            total = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
            variance = pl.reg.adds(pl.reg.muls(total, 1.0 / WINDOW_HEAD_DIM, full), 1.0e-6, full)
            row_slot = pl.reg.compares(lane, pl.cast(row, pl.UINT32), full, predicate="eq")
            variances = pl.reg.select(row_slot, variance, variances)

        correction_full = pl.reg.full_mask(lanes=64)
        correction_one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        correction_variance = variances
        active_rows = pl.reg.active_mask(rows, lanes=64)
        reciprocal = pl.reg.div(correction_one, correction_variance, active_rows)
        root = pl.reg.sqrt(reciprocal, active_rows)
        product = pl.reg.mul(pl.reg.muls(correction_variance, -0.5, active_rows), root, active_rows)
        three_halves = pl.reg.broadcast(1.5, lanes=64, dtype=pl.FP32)
        factor = pl.reg.mula(three_halves, product, root, active_rows)
        inverse = pl.reg.mul(root, factor, active_rows)
        negative_variance = pl.reg.muls(correction_variance, -1.0, active_rows)
        correction = pl.reg.mula(correction_one, negative_variance, reciprocal, active_rows)
        negative_inverse = pl.reg.muls(inverse, -1.0, active_rows)
        error = pl.reg.mula(reciprocal, negative_inverse, inverse, correction_full)
        correction = pl.reg.mula(correction, correction_variance, error, active_rows)
        correction = pl.reg.mul(correction, inverse, correction_full)
        half = pl.reg.broadcast(0.5, lanes=64, dtype=pl.FP32)
        inverse = pl.reg.mula(inverse, correction, half, active_rows)
        variance_bits = pl.reg.interpret_cast(correction_variance, dtype=pl.UINT32)
        is_infinite = pl.reg.compares(variance_bits, 2139095040, correction_full, predicate="eq")
        is_zero = pl.reg.compares(variance_bits, 0, correction_full, predicate="eq")
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        infinity_bits = pl.reg.broadcast(2139095040, lanes=64, dtype=pl.UINT32)
        infinity = pl.reg.interpret_cast(infinity_bits, dtype=pl.FP32)
        inverse = pl.reg.select(is_infinite, zero, inverse)
        inverse = pl.reg.select(is_zero, infinity, inverse)

        full = pl.reg.full_mask(lanes=64)
        rope_mask = pl.reg.active_mask(32, lanes=64)
        groups = pl.reg.full_mask(lanes=2)
        low_lane = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        high_lane = pl.reg.broadcast(32, lanes=64, dtype=pl.UINT32)
        pair_lane = pl.reg.active_mask(1, lanes=64)
        pair_offset = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT16)
        for row in pl.hardware_loop(WINDOW_ROW_TILE):
            row_index = pl.reg.broadcast(pl.cast(row, pl.UINT32), lanes=64, dtype=pl.UINT32)
            inverse_row = pl.reg.gather_lanes(inverse, row_index)
            for phase in pl.unroll(2):
                for segment_index in pl.hardware_loop(7 - phase * 6):
                    segment = segment_index + phase * 7
                    column = segment * 64
                    value = pl.reg.convert(pl.reg.load(raw, row * HEAD_DIM + column, lanes=64), dtype=pl.FP32)
                    weight = pl.reg.convert(pl.reg.load(gain, column, lanes=64), dtype=pl.FP32)
                    normalized = pl.reg.mul(pl.reg.mul(value, inverse_row, full), weight, full)
                    rounded = pl.reg.convert(normalized, dtype=pl.BF16, rounding="R", saturate=True)
                    value = pl.reg.convert(rounded, dtype=pl.FP32)
                    if phase == 1:
                        cosine = pl.reg.load(rope, row * 64, lanes=64)
                        sine = pl.reg.load(rope, row * 64 + 32, lanes=64)
                        even, odd = pl.reg.dintlv(value, value, full)
                        real = pl.reg.mula(pl.reg.mul(odd, pl.reg.muls(sine, -1.0, rope_mask), rope_mask), even, cosine, rope_mask)
                        imag = pl.reg.mula(pl.reg.mul(odd, cosine, rope_mask), even, sine, rope_mask)
                        rotated, _ = pl.reg.intlv(real, imag, full)
                        value = pl.reg.convert(pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=True), dtype=pl.FP32)
                    maximum = pl.reg.reduce_max(pl.reg.abs(value, full), full, group_size=32)
                    max_bits = pl.reg.interpret_cast(maximum, dtype=pl.INT32)
                    exponent = pl.reg.maximums(pl.reg.shift_rights(pl.reg.adds(max_bits, -(993 * 65536), groups), 23, groups), 105, groups)
                    inverse_code = pl.reg.adds(pl.reg.muls(exponent, -1, groups), 254, groups)
                    inverse_bits = pl.reg.shift_lefts(inverse_code, 23, groups)
                    inverse_scale = pl.reg.group_broadcast(pl.reg.interpret_cast(inverse_bits, dtype=pl.FP32), lanes=64)
                    scaled = pl.reg.mul(value, inverse_scale, full)
                    scaled = pl.reg.maximums(pl.reg.minimums(scaled, 448.0, full), -448.0, full)
                    fp8 = pl.reg.convert(scaled, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                    _payload = pl.reg.store(output, row * 544 + column, pl.reg.interpret_cast(fp8, dtype=pl.UINT8))
                    codes = pl.reg.group_broadcast(pl.reg.interpret_cast(exponent, dtype=pl.UINT32), lanes=64)
                    low = pl.reg.gather_lanes(codes, low_lane)
                    high = pl.reg.shift_lefts(pl.reg.gather_lanes(codes, high_lane), 8, full)
                    packed = pl.reg.convert(pl.reg.bitwise_or(low, high), dtype=pl.UINT16, saturate=False)
                    _codes = pl.reg.scatter(output_pairs, pair_offset, packed, pair_lane, base_offset=row * 272 + HEAD_DIM // 2 + segment)


@pl.jit.inline(auto_scope=False)
def _native_cache(
    projected: pl.Tensor, weight: pl.Tensor, angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor,
    cache: pl.Tensor,
    lane: pl.Scalar[pl.INDEX], vector_count: pl.Scalar[pl.INDEX], down_event: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
):
    """Normalize and rotate KV, then emit the native 528-byte rows."""
    gain = pl.load(weight, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
    slot_count = pl.tensor.dim(cache, 0) * PAGE_ROWS
    cache_flat = pl.tensor.view(cache, [slot_count, CACHE_BYTES])
    for chunk in pl.range(lane, rows // WINDOW_ROW_TILE, vector_count):
        row = chunk * WINDOW_ROW_TILE
        rope = pl.tile.create([WINDOW_ROW_TILE, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        for index in pl.range(WINDOW_ROW_TILE):
            slot = pl.cast(pl.read(slots, [row + index]), pl.INDEX)
            angle_row = 0
            if slot >= 0 and slot < slot_count:
                angle_row = pl.cast(pl.read(row_ids, [row + index]), pl.INDEX)
            rope = pl.tile.gather_row(
                rope, angles, [index, 0], [angle_row, 0], [WINDOW_ROW_TILE, 64], valid_shape=[1, 64],
            )
        if chunk == lane:
            pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
        kv = pl.load(projected, [row, Q_LORA], [WINDOW_ROW_TILE, HEAD_DIM], target_memory=pl.Mem.Vec)
        raw = pl.reshape(kv, [WINDOW_ROW_TILE * HEAD_DIM])
        rope_flat = pl.reshape(rope, [WINDOW_ROW_TILE * 64])
        output = pl.create_tile([WINDOW_ROW_TILE * 544], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
        _kv_transform(raw, gain, rope_flat, output)
        output_rows = pl.reshape(output, [WINDOW_ROW_TILE, 544])
        for index in pl.range(WINDOW_ROW_TILE):
            slot = pl.cast(pl.read(slots, [row + index]), pl.INDEX)
            if slot >= 0 and slot < slot_count:
                entry = pl.tile.slice(output_rows, [1, 544], [index, 0], valid_shape=[1, CACHE_BYTES])
                _stored = pl.store(entry, [slot, 0], cache_flat)
    return cache


@pl.jit.inline(auto_scope=False)
def _stage_weight(
    dst0: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat],
    dst1: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat],
    dst2: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat],
    dst3: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat],
    packed: pl.Tile[[lane_rows, 256], pl.UINT8, pl.Mem.Vec],  # noqa: F821
    lane: pl.Scalar[pl.INDEX], bank: pl.Scalar[pl.INDEX], lane_rows: pl.constexpr, is_up: pl.constexpr,
    ub_slot: pl.constexpr, tail: pl.constexpr,
):
    raw = pl.reinterpret_view(packed, pl.BF16, shape=[lane_rows * 128])
    if not is_up:
        # Each panel has one padding row. The NZ view gives TINSERT the
        # physical pitch and the valid row count independently.
        storage: pl.Tile[
            [(lane_rows + 1) * 128], pl.BF16, pl.MemRef("down_weight_nz", slots=2)[ub_slot], pl.Mem.Vec,
        ] = pl.tile.create([(lane_rows + 1) * 128], pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=128)
            for row in pl.hardware_loop(lane_rows):
                values = pl.reg.load(raw, row * 128, lanes=128)
                _packed = pl.reg.store(storage, row * 16, values, mask, block_stride=lane_rows + 1)
        view: pl.Tile[
            [lane_rows + 1, 128], pl.BF16, pl.MemRef("down_weight_nz", slots=2)[ub_slot], pl.Mem.Vec,
            pl.TileView(valid_shape=[lane_rows, 128], blayout=pl.TileLayout.col_major,
                        slayout=pl.TileLayout.row_major, fractal=512),
        ] = pl.tile.create([lane_rows + 1, 128], pl.BF16, target_memory=pl.Mem.Vec)
        nz = view
    else:
        if ub_slot == 0:
            nz: pl.Tile[
                [lane_rows, 128], pl.BF16, pl.MemRef("stage_weight_nz0"), pl.Mem.Vec,
                pl.TileView(
                    blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one,
                ),
            ] = pl.tile.create([lane_rows, 128], pl.BF16, target_memory=pl.Mem.Vec)
        else:
            nz: pl.Tile[
                [lane_rows, 128], pl.BF16, pl.MemRef("stage_weight_nz1"), pl.Mem.Vec,
                pl.TileView(
                    blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one,
                ),
            ] = pl.tile.create([lane_rows, 128], pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=128)
            for row in pl.hardware_loop(lane_rows):
                values = pl.reg.load(raw, row * 128, lanes=128)
                _packed = pl.reg.store(nz, row * 16, values, mask, block_stride=lane_rows + 1)
    if tail:
        destination = bank * 2
        row_offset = lane * 64
    elif is_up:
        destination = bank * 2 + lane
        row_offset = 0
    else:
        destination = bank
        row_offset = lane * lane_rows
    if destination == 0:
        _sent = pl.tile.assemble(dst0, nz, [row_offset, 0])
    elif destination == 1:
        _sent = pl.tile.assemble(dst1, nz, [row_offset, 0])
    elif destination == 2:
        _sent = pl.tile.assemble(dst2, nz, [row_offset, 0])
    else:
        _sent = pl.tile.assemble(dst3, nz, [row_offset, 0])
    pl.system.set_intra_block(pl.cast(4 + bank + lane * 16, pl.INT32), pipe=pl.PipeType.MTE3)


@pl.jit.inline(auto_scope=False)
def _stage_up_weight(
    dst0: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat],
    dst1: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat],
    dst2: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat],
    dst3: pl.Tile[[128, 128], pl.BF16, pl.Mem.Mat],
    weights: pl.Tensor, col: pl.Scalar[pl.INDEX], k: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX], bank: pl.Scalar[pl.INDEX], lane_rows: pl.constexpr, tail: pl.constexpr,
    query_width: pl.constexpr,
):
    weight_bytes = pl.tensor.view(weights, [query_width * Q_LORA], offsets=[UP_OFFSET])
    matrix = pl.tensor.view(weight_bytes, [query_width, Q_LORA])
    packed = pl.tile.load(
        matrix, [col + lane * lane_rows, k], [lane_rows, 256], target_memory=pl.Mem.Vec,
        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
    )
    _stage_weight(dst0, dst1, dst2, dst3, packed, lane, bank, lane_rows, True, 0, tail)


@pl.jit.incore(level=pl.Level.AIC)
def _qkv_cube(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, qb_payload: pl.Tensor, qb_scale: pl.Tensor,
    down: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, up_m_tile: pl.constexpr,
    query_width: pl.constexpr,
    up_batch_count: pl.constexpr,
):
    """Run both GEMMs and order the intermediate GM buffers with events."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    up_l0a: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 65536, pinned=True)
    down_left0: pl.Tile[
        [128, 256], pl.FP8E4M3FN, pl.MemRef(up_l0a, 0, 32768), pl.Mem.Left,
    ] = pl.tile.create([128, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
    down_left1: pl.Tile[
        [128, 256], pl.FP8E4M3FN, pl.MemRef(up_l0a, 32768, 32768), pl.Mem.Left,
    ] = pl.tile.create([128, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
    cube = pl.tile.get_block_idx()
    cores = pl.tile.get_block_num()
    weight0: pl.Tile[
        [128, 256], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=4)[0], pl.Mem.Mat,
    ] = pl.tile.create([128, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    weight1: pl.Tile[
        [128, 256], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=4)[1], pl.Mem.Mat,
    ] = pl.tile.create([128, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    weight2: pl.Tile[
        [128, 256], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=4)[2], pl.Mem.Mat,
    ] = pl.tile.create([128, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    weight3: pl.Tile[
        [128, 256], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=4)[3], pl.Mem.Mat,
    ] = pl.tile.create([128, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    scale_bytes = pl.tensor.view(weights, [DOWN_WIDTH * (D // 32)], offsets=[DOWN_SCALE_OFFSET])
    # Two bytes per scale pair preserve the packed GM layout in the NZ load.
    wkv_scale = pl.tensor.view(scale_bytes, [D // 64, 2 * DOWN_WIDTH])
    columns = DOWN_WIDTH // DOWN_N_TILE
    tasks = ((256 + 128 - 1) // 128) * columns
    for task in pl.range(cube, tasks, cores):
        row = task // columns * 128
        col = task % columns * 112
        valid_rows = pl.min(128, 256 - row)
        acc = pl.tile.create([128, DOWN_N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for slot in pl.unroll(2):
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
        for cycle in pl.unroll(D // (4 * DOWN_K_TILE)):
            scale_bank = cycle % 2
            # Keep four payload panels per operand in contiguous L1 slots.
            if cycle > 0:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            k = cycle * (4 * 256)
            a0: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[0], pl.Mem.Mat] = pl.load(payload, [row, k], [128, 256], target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            if cycle >= 2:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + scale_bank, core_type=pl.KernelType.AIC)
            scale_row = cycle * 16
            _packed_a: pl.Tile[[16, 128], pl.INT16, pl.MemRef("down_scale_a", slots=2)[scale_bank], pl.Mem.Mat] = pl.load(
                scales, [scale_row, row], [16, 128], target_memory=pl.Mem.Mat,
            )
            _packed_b: pl.Tile[[16, 2 * DOWN_N_TILE], pl.UINT8, pl.MemRef("down_scale_b", slots=2)[scale_bank], pl.Mem.Mat] = pl.load(
                wkv_scale, [scale_row, 2 * col], [16, 2 * DOWN_N_TILE], target_memory=pl.Mem.Mat,
            )
            if scale_bank == 0:
                full_sa: pl.Tile[
                    [128, 32], pl.FP8E8M0, pl.MemRef("down_scale_a", slots=2)[0], pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
                ] = pl.tile.create([128, 32], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
                full_sb: pl.Tile[
                    [32, DOWN_N_TILE], pl.FP8E8M0, pl.MemRef("down_scale_b", slots=2)[0], pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
                ] = pl.tile.create([32, DOWN_N_TILE], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
            else:
                full_sa: pl.Tile[
                    [128, 32], pl.FP8E8M0, pl.MemRef("down_scale_a", slots=2)[1], pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
                ] = pl.tile.create([128, 32], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
                full_sb: pl.Tile[
                    [32, DOWN_N_TILE], pl.FP8E8M0, pl.MemRef("down_scale_b", slots=2)[1], pl.Mem.Mat,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
                ] = pl.tile.create([32, DOWN_N_TILE], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4 + scale_bank, core_type=pl.KernelType.AIC)
            for bank in pl.unroll(4):
                if bank == 0:
                    a = a0
                else:
                    # Refill each L1 panel immediately before consuming it.
                    if cycle > 0:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank, core_type=pl.KernelType.AIC)
                    k = (cycle * 4 + bank) * DOWN_K_TILE
                    a: pl.Tile[
                        [128, DOWN_K_TILE], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[bank], pl.Mem.Mat,
                    ] = pl.load(payload, [row, k], [128, DOWN_K_TILE], target_memory=pl.Mem.Mat)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                for lane in pl.unroll(2):
                    pl.system.wait_intra_block(pl.cast(4 + bank + lane * 16, pl.INT32), pipe=pl.PipeType.MTE1)
                weight_packet = weight0
                if bank == 1:
                    weight_packet = weight1
                elif bank == 2:
                    weight_packet = weight2
                elif bank == 3:
                    weight_packet = weight3
                b = pl.tile.transpose_view(pl.set_validshape(weight_packet, DOWN_N_TILE, DOWN_K_TILE))
                slot = bank % 2
                k_group = bank * (256 // 32)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                if slot == 0:
                    left_dst = down_left0
                else:
                    left_dst = down_left1
                left = pl.tile.extract_into(left_dst, a, 0, 0)
                right: pl.Tile[[256, DOWN_N_TILE], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[slot], pl.Mem.Right] = pl.tile.extract(b, 0, 0, [256, DOWN_N_TILE], target_memory=pl.Mem.Right)
                if bank == 0:
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4 + scale_bank, core_type=pl.KernelType.AIC)
                # A5 derives the MX scale address from the payload address divided by 16.
                left_scale: pl.Tile[[128, 256 // 32], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2 * slot], pl.Mem.LeftScale] = pl.tile.extract(full_sa, 0, k_group, [128, 256 // 32], target_memory=pl.Mem.LeftScale)
                right_scale: pl.Tile[[256 // 32, DOWN_N_TILE], pl.FP8E8M0, pl.MemRef("kv_decode_right_scale", slots=3)[2 * slot], pl.Mem.RightScale] = pl.tile.extract(full_sb, k_group, 0, [256 // 32, DOWN_N_TILE], target_memory=pl.Mem.RightScale)
                if bank == 3 and cycle + 2 < D // (4 * DOWN_K_TILE):
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + scale_bank, core_type=pl.KernelType.AIC)
                if bank == 1 and cycle + 1 == D // (4 * DOWN_K_TILE):
                    pl.system.set_intra_block(WEIGHT_RING_RETIRED, pipe=pl.PipeType.MTE1)
                    pl.system.set_intra_block(WEIGHT_RING_RETIRED + 16, pipe=pl.PipeType.MTE1)
                if cycle + 1 < D // (4 * DOWN_K_TILE):
                    for lane in pl.unroll(2):
                        pl.system.set_intra_block(pl.cast(bank + lane * 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, slot, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, slot, core_type=pl.KernelType.AIC)
                if bank == 0 and cycle == 0:
                    acc = pl.matmul_mx(left, left_scale, right, right_scale, acc_phase=pl.AccPhase.Partial)
                elif bank == 3 and cycle == 4:
                    acc = pl.matmul_mx_acc(
                        acc, left, left_scale, right, right_scale, acc_phase=pl.AccPhase.Final,
                    )
                    down = pl.store(acc, [row, col], down, st_phase=pl.STPhase.Final)
                else:
                    acc = pl.matmul_mx_acc(
                        acc, left, left_scale, right, right_scale, acc_phase=pl.AccPhase.Partial,
                    )
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
        for slot in pl.unroll(2):
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
        # Finish this tile before loading the next tile into the same L1 banks.
        if task + cores < tasks:
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    # Wait for the final output store before this cube returns.
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    pl.system.sync_set(0, pipe=pl.PipeType.FIX, ffts_mode=0)
    pl.system.sync_wait(0, pipe=pl.PipeType.FIX)
    pl.system.set_intra_block(DOWN_DONE, pipe=pl.PipeType.FIX)
    pl.system.set_intra_block(DOWN_DONE + 16, pipe=pl.PipeType.FIX)
    for lane in pl.unroll(2):
        pl.system.set_intra_block(pl.cast(1 + lane * 16, pl.INT32), pipe=pl.PipeType.FIX)
    up_scale_offset = UP_OFFSET + query_width * Q_LORA
    up_scale_bytes = pl.tensor.view(weights, [query_width * (Q_LORA // 32)], offsets=[up_scale_offset])
    up_wkv_scale = pl.tensor.view(up_scale_bytes, [Q_LORA // 64, 2 * query_width])
    first_packed_b: pl.Tile[
        [32, 2 * UP_N_TILE], pl.UINT8, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
    ] = pl.load(
        up_wkv_scale, [0, 2 * cube * UP_N_TILE], [32, 2 * UP_N_TILE],
        valid_shape=[Q_LORA // 64, 2 * UP_N_TILE], target_memory=pl.Mem.Mat,
    )
    pl.system.wait_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.FIX)
    pl.system.sync_set(1, pipe=pl.PipeType.FIX, ffts_mode=0)
    pl.system.wait_intra_block(QUERY_READY, pipe=pl.PipeType.FIX)
    pl.system.sync_set(2, pipe=pl.PipeType.FIX, ffts_mode=0)
    pl.system.sync_wait(1, pipe=pl.PipeType.MTE2)
    up_panel_k = 2 * UP_K_TILE
    # Each Query panel is already NZ in GM. Copy its contiguous bytes into L1.
    activation_bytes = pl.tensor.view(qb_payload, [Q_PANELS, 256 * FIRST_K])
    _first_query: pl.Tile[
        [1, 256 * FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[0], pl.Mem.Mat,
    ] = pl.load(activation_bytes, [0, 0], [1, 256 * FIRST_K], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
    scale_bytes = pl.tensor.view(qb_scale, [256 * (Q_LORA // 32)])
    first_scale_bytes = pl.tensor.view(scale_bytes, [256 * (FIRST_K // 32)], offsets=[0])
    tail_scale_bytes = pl.tensor.view(
        scale_bytes, [256 * ((Q_LORA - FIRST_K) // 32)], offsets=[256 * (FIRST_K // 32)],
    )
    first_scale_gm = pl.tensor.view(first_scale_bytes, [FIRST_K // 32, 256], layout=pl.MX_B_DN)
    tail_scale_gm = pl.tensor.view(tail_scale_bytes, [(Q_LORA - FIRST_K) // 32, 256], layout=pl.MX_B_DN)
    _first_scale_load: pl.Tile[
        [FIRST_K // 32, 256], pl.FP8E8M0,
        pl.MemRef("up_first_scale"), pl.Mem.Mat,
    ] = pl.load(first_scale_gm, [0, 0], [FIRST_K // 32, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
    first_scales = pl.tile.transpose_view(_first_scale_load)
    tail_nn: pl.Tile[
        [(Q_LORA - FIRST_K) // 32, 256], pl.FP8E8M0,
        pl.Mem.Mat,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
    ] = pl.tile.create([(Q_LORA - FIRST_K) // 32, 256], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
    # The V2C packet may be ready before the GM loads of Q and its scale.
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
    right_bank0 = pl.tile.transpose_view(weight0)
    right_bank1 = pl.tile.transpose_view(weight1)
    right_bank2 = pl.tile.transpose_view(weight2)
    right_bank3 = pl.tile.transpose_view(weight3)
    up_full_tasks = query_width // (QKV_CLUSTERS * UP_N_TILE) * QKV_CLUSTERS
    up_full_width = up_full_tasks * UP_N_TILE
    up_tail_n = (query_width - up_full_width) // QKV_CLUSTERS
    for batch in pl.unroll(up_batch_count):
        if batch == 0:
            origin = 0
            limit = up_full_tasks
            panel_cols = UP_N_TILE
        else:
            origin = up_full_tasks
            limit = up_full_tasks + QKV_CLUSTERS
            panel_cols = up_tail_n
        for up_task in pl.range(cube + origin, limit, cores):
            up_row = 0
            if batch == 0:
                up_col = up_task * UP_N_TILE
            else:
                up_col = up_full_width + cube * up_tail_n
            # The 32-byte NZ box holds 16 adjacent exponent pairs.
            if up_task != cube:
                _next_packed_b: pl.Tile[
                    [32, 2 * UP_N_TILE], pl.UINT8, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
                ] = pl.load(
                    up_wkv_scale, [0, 2 * up_col], [32, 2 * UP_N_TILE],
                    valid_shape=[Q_LORA // 64, 2 * panel_cols], target_memory=pl.Mem.Mat,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
            up_full_sb: pl.Tile[
                [(1280 + 1023) // 1024 * 32, UP_N_TILE], pl.FP8E8M0, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
            ] = pl.tile.create([(1280 + 1023) // 1024 * 32, UP_N_TILE], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
            # Match the native partition: a 256-column panel feeds two 128-column
            # accumulators, and each 256-wide K panel is consumed in two K128 steps.
            up_acc0 = pl.tile.create([256, UP_N_TILE // 2], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            up_acc1 = pl.tile.create([256, UP_N_TILE // 2], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for slot in pl.unroll(2):
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            for phase in pl.unroll(3):
                if phase == 0:
                    begin, end = 0, 1
                elif phase == 1:
                    begin, end = 1, Q_PANELS - 1
                else:
                    begin, end = Q_PANELS - 1, Q_PANELS
                for step in pl.range(begin, end):
                    k_base = step * up_panel_k
                    if step > 0:
                        if up_task == cube:
                            if step == 1:
                                # Every AIV0 must finish publishing the tail before either GM read.
                                pl.system.sync_wait(2, pipe=pl.PipeType.MTE2)
                            _loaded_activation: pl.Tile[
                                [1, 256 * FIRST_K], pl.FP8E4M3FN,
                                pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                            ] = pl.load(
                                activation_bytes, [step, 0], [1, 256 * FIRST_K],
                                target_memory=pl.Mem.Mat,
                            )
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                            if step == 1:
                                tail_nn: pl.Tile[
                                    [(Q_LORA - FIRST_K) // 32, 256], pl.FP8E8M0,
                                    pl.Mem.Mat,
                                ] = pl.load(
                                    tail_scale_gm, [0, 0], [(Q_LORA - FIRST_K) // 32, 256],
                                    target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM,
                                )
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
                    activation: pl.Tile[
                        [256, FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                    ] = pl.tile.create([256, FIRST_K], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    panel = (up_task // cores + step) % 2
                    # Fill each K128 A slot together with the first N128 half. The second half
                    # reuses A after the Cube has released the matching B slot.
                    pl.system.wait_intra_block(pl.cast(4 + panel, pl.INT32), pipe=pl.PipeType.MTE1)
                    if batch != 0:
                        pl.system.wait_intra_block(pl.cast(4 + panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    if up_task == cube:
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                    up_left0: pl.Tile[
                        [256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(up_l0a, 0, 32768), pl.Mem.Left,
                    ] = pl.tile.extract(
                        activation, 0, 0, [256, UP_K_TILE], target_memory=pl.Mem.Left,
                    )
                    k_offset = 0
                    n_offset = 0
                    if panel == 0:
                        up_right0: pl.Tile[
                            [UP_K_TILE, UP_N_TILE // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[0], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank0, k_offset, 0, [UP_K_TILE, UP_N_TILE // 2], target_memory=pl.Mem.Right,
                        )
                    else:
                        up_right0: pl.Tile[
                            [UP_K_TILE, UP_N_TILE // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[0], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank2, k_offset, 0, [UP_K_TILE, UP_N_TILE // 2], target_memory=pl.Mem.Right,
                        )
                    # L0 payload copies can issue before the scale DMA completes.
                    if phase == 0 or (up_task == cube and step == 1):
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 6, core_type=pl.KernelType.AIC)
                    tail_scales = pl.tile.transpose_view(tail_nn)
                    if phase == 0:
                        up_scale0: pl.Tile[
                            [256, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[0], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            first_scales, 0, 0, [256, UP_K_TILE // 32], target_memory=pl.Mem.LeftScale,
                        )
                    else:
                        tail_offset = k_base - FIRST_K
                        up_scale0: pl.Tile[
                            [256, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[0], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            tail_scales, 0, tail_offset // 32, [256, UP_K_TILE // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                    up_right_scale0: pl.Tile[
                        [UP_K_TILE // 32, UP_N_TILE // 2], pl.FP8E8M0, pl.MemRef('kv_decode_right_scale', slots=3)[0], pl.Mem.RightScale,
                    ] = pl.tile.extract(
                        up_full_sb, (k_base + k_offset) // 32, n_offset, [UP_K_TILE // 32, UP_N_TILE // 2],
                        target_memory=pl.Mem.RightScale,
                    )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    if phase == 0:
                        up_acc0 = pl.matmul_mx(
                            up_left0, up_scale0, up_right0, up_right_scale0, acc_phase=pl.AccPhase.Partial,
                        )
                    else:
                        up_acc0 = pl.matmul_mx_acc(
                            up_acc0, up_left0, up_scale0, up_right0, up_right_scale0, acc_phase=pl.AccPhase.Partial,
                        )
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if phase == 0:
                        up_left1: pl.Tile[
                            [256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(up_l0a, 32768, 32768), pl.Mem.Left,
                        ] = pl.tile.extract(
                            activation, 0, UP_K_TILE, [256, UP_K_TILE], target_memory=pl.Mem.Left,
                        )
                        up_scale1: pl.Tile[
                            [256, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[2], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            first_scales, 0, UP_K_TILE // 32, [256, UP_K_TILE // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                    else:
                        tail_offset = k_base + UP_K_TILE - FIRST_K
                        up_left1: pl.Tile[
                            [256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(up_l0a, 32768, 32768), pl.Mem.Left,
                        ] = pl.tile.extract(
                            activation, 0, UP_K_TILE, [256, UP_K_TILE], target_memory=pl.Mem.Left,
                        )
                        up_scale1: pl.Tile[
                            [256, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[2], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            tail_scales, 0, tail_offset // 32, [256, UP_K_TILE // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                    k_offset = UP_K_TILE
                    n_offset = 0
                    if panel == 0:
                        up_right1: pl.Tile[
                            [UP_K_TILE, UP_N_TILE // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[1], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank0, k_offset, 0, [UP_K_TILE, UP_N_TILE // 2], target_memory=pl.Mem.Right,
                        )
                    else:
                        up_right1: pl.Tile[
                            [UP_K_TILE, UP_N_TILE // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[1], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank2, k_offset, 0, [UP_K_TILE, UP_N_TILE // 2], target_memory=pl.Mem.Right,
                        )
                    up_right_scale1: pl.Tile[
                        [UP_K_TILE // 32, UP_N_TILE // 2], pl.FP8E8M0, pl.MemRef('kv_decode_right_scale', slots=3)[2], pl.Mem.RightScale,
                    ] = pl.tile.extract(
                        up_full_sb, (k_base + k_offset) // 32, n_offset, [UP_K_TILE // 32, UP_N_TILE // 2],
                        target_memory=pl.Mem.RightScale,
                    )
                    pl.system.set_intra_block(pl.cast(panel, pl.INT32), pipe=pl.PipeType.MTE1)
                    if batch != 0:
                        pl.system.set_intra_block(pl.cast(panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    if phase == 2:
                        up_acc0 = pl.matmul_mx_acc(
                            up_acc0, up_left1, up_scale1, up_right1, up_right_scale1, acc_phase=pl.AccPhase.Final,
                        )
                        query = pl.store(up_acc0, [up_row, up_col], query, st_phase=pl.STPhase.Final)
                    else:
                        up_acc0 = pl.matmul_mx_acc(
                            up_acc0, up_left1, up_scale1, up_right1, up_right_scale1, acc_phase=pl.AccPhase.Partial,
                        )
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if batch == 0:
                        pl.system.wait_intra_block(pl.cast(4 + panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                        k_offset = 0
                        n_offset = UP_N_TILE // 2
                        if panel == 0:
                            up_right0: pl.Tile[
                                [UP_K_TILE, UP_N_TILE // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[0], pl.Mem.Right,
                            ] = pl.tile.extract(
                                right_bank1, k_offset, 0, [UP_K_TILE, UP_N_TILE // 2], target_memory=pl.Mem.Right,
                            )
                        else:
                            up_right0: pl.Tile[
                                [UP_K_TILE, UP_N_TILE // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[0], pl.Mem.Right,
                            ] = pl.tile.extract(
                                right_bank3, k_offset, 0, [UP_K_TILE, UP_N_TILE // 2], target_memory=pl.Mem.Right,
                            )
                        up_right_scale0: pl.Tile[
                            [UP_K_TILE // 32, UP_N_TILE // 2], pl.FP8E8M0, pl.MemRef('kv_decode_right_scale', slots=3)[0], pl.Mem.RightScale,
                        ] = pl.tile.extract(
                            up_full_sb, (k_base + k_offset) // 32, n_offset, [UP_K_TILE // 32, UP_N_TILE // 2],
                            target_memory=pl.Mem.RightScale,
                        )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        if phase == 0:
                            up_acc1 = pl.matmul_mx(
                                up_left0, up_scale0, up_right0, up_right_scale0, acc_phase=pl.AccPhase.Partial,
                            )
                        else:
                            up_acc1 = pl.matmul_mx_acc(
                                up_acc1, up_left0, up_scale0, up_right0, up_right_scale0,
                                acc_phase=pl.AccPhase.Partial,
                            )
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                        k_offset = UP_K_TILE
                        n_offset = UP_N_TILE // 2
                        if panel == 0:
                            up_right1: pl.Tile[
                                [UP_K_TILE, UP_N_TILE // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[1], pl.Mem.Right,
                            ] = pl.tile.extract(
                                right_bank1, k_offset, 0, [UP_K_TILE, UP_N_TILE // 2], target_memory=pl.Mem.Right,
                            )
                        else:
                            up_right1: pl.Tile[
                                [UP_K_TILE, UP_N_TILE // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[1], pl.Mem.Right,
                            ] = pl.tile.extract(
                                right_bank3, k_offset, 0, [UP_K_TILE, UP_N_TILE // 2], target_memory=pl.Mem.Right,
                            )
                        up_right_scale1: pl.Tile[
                            [UP_K_TILE // 32, UP_N_TILE // 2], pl.FP8E8M0, pl.MemRef('kv_decode_right_scale', slots=3)[2], pl.Mem.RightScale,
                        ] = pl.tile.extract(
                            up_full_sb, (k_base + k_offset) // 32, n_offset, [UP_K_TILE // 32, UP_N_TILE // 2],
                            target_memory=pl.Mem.RightScale,
                        )
                        pl.system.set_intra_block(pl.cast(panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                        if phase == 2:
                            up_acc1 = pl.matmul_mx_acc(
                                up_acc1, up_left1, up_scale1, up_right1, up_right_scale1,
                                acc_phase=pl.AccPhase.Final,
                            )
                            query = pl.store(up_acc1, [up_row, up_col + n_offset], query, st_phase=pl.STPhase.Final)
                        else:
                            up_acc1 = pl.matmul_mx_acc(
                                up_acc1, up_left1, up_scale1, up_right1, up_right_scale1,
                                acc_phase=pl.AccPhase.Partial,
                            )
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            for slot in pl.unroll(2):
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    # Wait for the final output store before this cube returns.
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return down, query


@pl.jit.incore(level=pl.Level.AIV)
def _qkv_vector(
    down: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor], qb_payload: pl.Out[pl.Tensor], qb_scale: pl.Out[pl.Tensor],
    rows: pl.constexpr,
    query_width: pl.constexpr,
    up_tail_rows: pl.constexpr,
):
    """Publish Q-B's operands before parallel KV normalization and packing."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    subblock = pl.tile.get_subblock_idx()
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    weight0: pl.Tile[
        [128, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=4)[0], pl.Mem.Mat,
    ] = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Mat)
    weight1: pl.Tile[
        [128, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=4)[1], pl.Mem.Mat,
    ] = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Mat)
    weight2: pl.Tile[
        [128, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=4)[2], pl.Mem.Mat,
    ] = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Mat)
    weight3: pl.Tile[
        [128, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=4)[3], pl.Mem.Mat,
    ] = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Mat)
    down_weight_bytes = pl.tensor.view(weights, [DOWN_WIDTH * D], offsets=[0])
    down_weights = pl.tensor.view(down_weight_bytes, [DOWN_WIDTH, D])
    down_tiles_n = DOWN_WIDTH // DOWN_N_TILE
    down_tasks = (rows // 128) * down_tiles_n
    for task in pl.range(block, down_tasks, workers):
        col = (task % down_tiles_n) * DOWN_N_TILE
        lane_row = col + subblock * DOWN_LANE_ROWS
        for pair in pl.range(D // (2 * DOWN_K_TILE)):
            step = 2 * pair
            bank0 = step % 4
            bank1 = bank0 + 1
            raw0 = pl.tile.load(
                down_weights, [lane_row, step * DOWN_K_TILE], [DOWN_LANE_ROWS, DOWN_K_TILE],
                target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            raw1 = pl.tile.load(
                down_weights, [lane_row, (step + 1) * DOWN_K_TILE], [DOWN_LANE_ROWS, DOWN_K_TILE],
                target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            if step >= 4:
                pl.system.wait_intra_block(pl.cast(bank0 + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
            _stage_weight(weight0, weight1, weight2, weight3, raw0, subblock, bank0, DOWN_LANE_ROWS, False, 0, False)
            if step >= 4:
                pl.system.wait_intra_block(pl.cast(bank1 + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
            _stage_weight(weight0, weight1, weight2, weight3, raw1, subblock, bank1, DOWN_LANE_ROWS, False, 1, False)
    weight_event = pl.cast(WEIGHT_RING_RETIRED + 16 * subblock, pl.INT32)
    pl.system.wait_intra_block(weight_event, pipe=pl.PipeType.MTE3)
    up_full_tasks = query_width // (QKV_CLUSTERS * UP_N_TILE) * QKV_CLUSTERS
    up_full_width = up_full_tasks * UP_N_TILE
    up_tail_n = (query_width - up_full_width) // QKV_CLUSTERS
    _stage_up_weight(weight0, weight1, weight2, weight3, weights, block * UP_N_TILE, 0, subblock, 0, 128, False, query_width)
    down_event = pl.cast(DOWN_DONE + 16 * subblock, pl.INT32)
    if subblock == 0:
        _normalize_query(down, weights, qb_payload, qb_scale, block, down_event, rows, query_width)
        pl.system.set_intra_block(QUERY_READY, pipe=pl.PipeType.MTE3)
    else:
        cache = _native_cache(down, kv_norm, angles, row_ids, slots, cache, block, workers, down_event, rows)
    for up_task in pl.range(block, up_full_tasks, workers):
        for step in pl.range(Q_PANELS):
            if up_task != block or step != 0:
                bank = (up_task // workers + step) % 2
                pl.system.wait_intra_block(pl.cast(bank + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
                _stage_up_weight(
                    weight0, weight1, weight2, weight3, weights,
                    up_task * UP_N_TILE, step * FIRST_K, subblock, bank, 128, False, query_width,
                )
    if up_tail_n > 0:
        for step in pl.range(Q_PANELS):
            bank = (up_full_tasks // workers + step) % 2
            pl.system.wait_intra_block(pl.cast(bank + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
            _stage_up_weight(
                weight0, weight1, weight2, weight3, weights,
                up_full_width + block * up_tail_n, step * FIRST_K, subblock, bank, up_tail_rows, True, query_width,
            )
    return cache, qb_payload, qb_scale


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _qkv_group(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor,
    down: pl.InOut[pl.Tensor], qb_payload: pl.InOut[pl.Tensor], qb_scale: pl.InOut[pl.Tensor],
    cache: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, up_m_tile: pl.constexpr,
    query_width: pl.constexpr,
    up_batch_count: pl.constexpr,
    up_tail_rows: pl.constexpr,
):
    """Bind the explicitly synchronized Cube and Vector kernels to one task."""
    down, query = _qkv_cube(
        payload, scales, weights, qb_payload, qb_scale, down, query,
        rows, down_m_tile, up_m_tile, query_width, up_batch_count,
    )
    cache, qb_payload, qb_scale = _qkv_vector(
        down, weights, kv_norm, angles, row_ids, slots, cache, qb_payload, qb_scale, rows, query_width, up_tail_rows,
    )
    return down, qb_payload, qb_scale, cache, query


@pl.jit.inline(auto_scope=False)
def qkv_lora_incore(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor, query: pl.Out[pl.Tensor], cache: pl.InOut[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, up_m_tile: pl.constexpr,
    query_width: pl.constexpr,
    up_batch_count: pl.constexpr,
    up_tail_rows: pl.constexpr,
    deps: pl.Array[1, pl.TASK_ID], dep_count: pl.constexpr,
):
    """Launch the two Cube projections and both Vector epilogues as one MIX task."""
    down = pl.create_tensor([rows, DOWN_WIDTH], dtype=pl.BF16)
    qb_payload = pl.create_tensor([rows, Q_LORA], dtype=pl.FP8E4M3FN)
    qb_scale = pl.create_tensor([1, rows * (Q_LORA // 32)], dtype=pl.FP8E8M0)
    with pl.spmd(
        QKV_CLUSTERS, name_hint="qkv_lora_frontend_mix", sync_start=True,
        deps=[deps[i] for i in range(dep_count)],
    ):
        down, qb_payload, qb_scale, cache, query = _qkv_group(
            payload, scales, weights, kv_norm, angles, row_ids, slots,
            down, qb_payload, qb_scale, cache, query, rows, down_m_tile, up_m_tile, query_width, up_batch_count, up_tail_rows,
        )
    return query, cache
