# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim

"""Standalone PyPTO MIX implementation of packed V4.1 decode QKV.

The timed configuration uses 256 token rows on a full A5 device. Set
QKV_QWIDTH to 32768 or 36864 before importing this module.
"""

from __future__ import annotations

import os

import pypto.language as pl

from config import FLASH as M
from gemm import MX_M_TILE
from rmsnorm import EPS

D = M.hidden_size

HEAD_DIM = M.head_dim

Q_LORA = M.q_lora_rank

Q_NORM_FOLD = 1024

Q_NORM_SCALE_GROUP_TILE = ((Q_LORA // 64 + 7) // 8) * 8

WINDOW_HEAD_DIM = 512

WINDOW_ROW_TILE = 8

DOWN_WIDTH = Q_LORA + HEAD_DIM
CACHE_BYTES = 528
PAGE_ROWS = 128
QUERY_WIDTH = int(os.environ.get("QKV_QWIDTH", "32768"))
DOWN_SCALE_OFFSET = DOWN_WIDTH * D
UP_OFFSET = DOWN_SCALE_OFFSET + DOWN_WIDTH * (D // 32)
UP_SCALE_OFFSET = UP_OFFSET + QUERY_WIDTH * Q_LORA
GAMMA_OFFSET = UP_SCALE_OFFSET + QUERY_WIDTH * (Q_LORA // 32)
WEIGHT_BYTES = GAMMA_OFFSET + 2 * Q_LORA
DOWN_DONE = 9
QUERY_READY = 10
QUERY_FIRST_READY = 13
FIRST_K = 256
UP_N_TILE = int(os.environ.get("QKV_UP_N", "256"))
UP_K_TILE = int(os.environ.get("QKV_UP_K", "64"))
UP_BANKS = int(os.environ.get("QKV_UP_BANKS", "2"))


@pl.jit.inline(auto_scope=False)
def _q_prepare_norm(
    source: pl.Tile[[MX_M_TILE, Q_LORA], pl.BF16, pl.Mem.Vec, pl.TileView(stride=[Q_LORA, 1])],
    expanded: pl.Tile[[MX_M_TILE * Q_LORA], pl.FP32, pl.Mem.Vec],
    inverse_rows: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    active: pl.Scalar[pl.INDEX],
    full_storage_tile: pl.constexpr,
):
    """Compute one inverse RMS over the entire latent for each row."""
    # A partial source retains its two-dimensional valid region. A full
    # source can use a flat vector view for the same linear register offsets.
    if full_storage_tile:
        flat_source = pl.reshape(source, [MX_M_TILE * Q_LORA])
    # Share the widened input between the variance and normalization stages.
    with pl.reg_scope():
        for prepare_row in pl.hardware_loop(active):
            for prepare_chunk in pl.hardware_loop(Q_LORA // 128):
                prepare_offset = prepare_row * Q_LORA + prepare_chunk * 128
                if full_storage_tile:
                    prepare_source = pl.reg.load(flat_source, prepare_offset, lanes=128)
                else:
                    prepare_source = pl.reg.load(source, prepare_offset, lanes=128)
                prepare_value = pl.reg.convert(prepare_source, dtype=pl.FP32)
                _expanded = pl.reg.store(expanded, prepare_offset, prepare_value)

    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        partial_mask = pl.reg.active_mask(Q_NORM_FOLD // 64, lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        variances = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for row in pl.hardware_loop(active):
            row_offset = row * Q_LORA
            partials = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            # Fold the trailing 256 squares onto the first four vectors.
            for block in pl.hardware_loop((Q_LORA - Q_NORM_FOLD) // 64):
                column = block * 64
                value = pl.reg.load(expanded, row_offset + column, lanes=64)
                square = pl.reg.mul(value, value, full)
                folded = pl.reg.load(expanded, row_offset + Q_NORM_FOLD + column, lanes=64)
                folded_square = pl.reg.mul(folded, folded, full)
                square = pl.reg.add(square, folded_square, full)
                partial = pl.reg.reduce_sum(square, full, reassoc=True)
                partial_all = pl.reg.broadcast(partial, lanes=64, dtype=pl.FP32)
                slot = pl.reg.compares(lane, pl.cast(block, pl.UINT32), full, predicate="eq")
                partials = pl.reg.select(slot, partial_all, partials)
            for block_tail in pl.hardware_loop((2 * Q_NORM_FOLD - Q_LORA) // 64):
                block = block_tail + (Q_LORA - Q_NORM_FOLD) // 64
                column = block * 64
                value = pl.reg.load(expanded, row_offset + column, lanes=64)
                square = pl.reg.mul(value, value, full)
                partial = pl.reg.reduce_sum(square, full, reassoc=True)
                partial_all = pl.reg.broadcast(partial, lanes=64, dtype=pl.FP32)
                slot = pl.reg.compares(lane, pl.cast(block, pl.UINT32), full, predicate="eq")
                partials = pl.reg.select(slot, partial_all, partials)
            total = pl.reg.reduce_sum(partials, partial_mask, reassoc=True)
            total_all = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
            variance = pl.reg.muls(total_all, 1.0 / Q_LORA, full)
            row_slot = pl.reg.compares(lane, pl.cast(row, pl.UINT32), full, predicate="eq")
            variances = pl.reg.select(row_slot, variance, variances)

        _variance_written = pl.reg.store(inverse_rows, 0, variances, full)

    with pl.reg_scope():
        correction_full = pl.reg.full_mask(lanes=64)
        correction_variances = pl.reg.load(inverse_rows, 0, lanes=64)
        # Correct the reciprocal square root for all active rows together.
        active_mask = pl.reg.active_mask(active, lanes=64)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        half = pl.reg.broadcast(0.5, lanes=64, dtype=pl.FP32)
        three_halves = pl.reg.broadcast(1.5, lanes=64, dtype=pl.FP32)
        adjusted = pl.reg.adds(correction_variances, EPS, active_mask)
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

        _inverses_written = pl.reg.store(inverse_rows, 0, inverses, correction_full)



@pl.jit.inline(auto_scope=False)
def _q_apply_norm(
    gamma: pl.Tile[[Q_LORA], pl.BF16, pl.Mem.Vec],
    normalized: pl.Tile[[MX_M_TILE * Q_LORA], pl.BF16, pl.Mem.Vec],
    expanded: pl.Tile[[MX_M_TILE * Q_LORA], pl.FP32, pl.Mem.Vec],
    inverse_rows: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    active: pl.Scalar[pl.INDEX],
    k_start: pl.constexpr,
    k_extent: pl.constexpr,
):
    with pl.reg_scope():
        apply_full = pl.reg.full_mask(lanes=64)
        reloaded_inverses = pl.reg.load(inverse_rows, 0, lanes=64)
        first_only = pl.reg.active_mask(1, lanes=64)
        for norm_row in pl.hardware_loop(active):
            inverse_index = pl.reg.broadcast(pl.cast(norm_row, pl.UINT32), lanes=64, dtype=pl.UINT32)
            selected_inverse = pl.reg.gather_lanes(reloaded_inverses, inverse_index)
            scalar_inverse = pl.reg.reduce_max(selected_inverse, first_only)
            row_inverse = pl.reg.broadcast(scalar_inverse, lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(k_extent // 64):
                norm_column = k_start + chunk * 64
                offset = norm_row * Q_LORA + norm_column
                normalized_value = pl.reg.load(expanded, offset, lanes=64)
                gamma_raw = pl.reg.load(gamma, norm_column, lanes=64)
                gain = pl.reg.convert(gamma_raw, dtype=pl.FP32)
                gain = pl.reg.add(gain, gain, apply_full)
                normalized_value = pl.reg.mul(normalized_value, row_inverse, apply_full)
                normalized_value = pl.reg.mul(normalized_value, gain, apply_full)
                rounded = pl.reg.convert(normalized_value, dtype=pl.BF16, rounding="R", saturate=False)
                _latent_written = pl.reg.store(normalized, offset, rounded)

@pl.jit.inline(auto_scope=False)
def _q_norm_quant_rows(
    normalized: pl.Tile[[MX_M_TILE * Q_LORA], pl.BF16, pl.Mem.Vec],
    quant_words: pl.Tile[[MX_M_TILE * Q_LORA // 4], pl.UINT32, pl.Mem.Vec],
    row_scales: pl.Tile[[MX_M_TILE * 32], pl.UINT32, pl.Mem.Vec],
    active: pl.Scalar[pl.INDEX],
    ceil_scale: pl.constexpr,
    k_start: pl.constexpr,
    k_extent: pl.constexpr,
):
    # Read the same rounded BF16 values that are published as the Q latent.
    with pl.reg_scope():
        quant_full = pl.reg.full_mask(lanes=64)
        quant_wide_mask = pl.reg.full_mask(lanes=256)
        quant_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        pair_mask = pl.reg.full_mask(lanes=8)
        code_zero = pl.reg.broadcast(0, lanes=8, dtype=pl.INT32)
        code_one = pl.reg.broadcast(1, lanes=8, dtype=pl.INT32)
        # Each 256-element chunk contributes four adjacent scale pairs.
        pair_bits = pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32)
        pair_lane = pl.reg.bitwise_and(quant_lane, pair_bits)
        first_lane = pl.reg.shift_lefts(pair_lane, 4, quant_full)
        last_lane = pl.reg.adds(first_lane, 8, quant_full)
        chunk_lane = pl.reg.shift_rights(quant_lane, 2, quant_full)
        empty_codes = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        # Keep one packed scale pair in the low half of each word.
        code_prefix = pl.reg.active_mask(32, lanes=64)
        for quant_row in pl.hardware_loop(active):
            row_codes = empty_codes
            for quant_chunk in pl.hardware_loop(k_extent // 256):
                quant_column = k_start + quant_chunk * 256
                quant_offset = quant_row * Q_LORA + quant_column
                quant_input = pl.reg.load(normalized, quant_offset, lanes=256)
                quant_value = pl.reg.convert(quant_input, dtype=pl.FP32)

                # Quantize eight groups of 32 with independent shared exponents.
                magnitude = pl.reg.abs(quant_value, quant_wide_mask)
                maximum = pl.reg.reduce_max(magnitude, quant_wide_mask, group_size=32)
                maximum_bits = pl.reg.interpret_cast(maximum, dtype=pl.INT32)
                if ceil_scale:
                    # Ceil the power-of-two scale against E4M3's maximum finite value (448).
                    adjusted = pl.reg.adds(maximum_bits, -65011713, pair_mask)
                    exponent = pl.reg.shift_rights(adjusted, 23, pair_mask)
                    exponent = pl.reg.maximums(exponent, 105, pair_mask)
                else:
                    exponent = pl.reg.shift_rights(maximum_bits, 23, pair_mask)
                    exponent = pl.reg.adds(exponent, -8, pair_mask)
                    exponent = pl.reg.maximum(exponent, code_zero, pair_mask)
                nonzero = pl.reg.minimum(exponent, code_one, pair_mask)
                reciprocal_code = pl.reg.muls(exponent, -1, pair_mask)
                reciprocal_code = pl.reg.adds(reciprocal_code, 254, pair_mask)
                reciprocal_code = pl.reg.mul(reciprocal_code, nonzero, pair_mask)
                reciprocal_bits = pl.reg.shift_lefts(reciprocal_code, 23, pair_mask)
                group_inverse = pl.reg.interpret_cast(reciprocal_bits, dtype=pl.FP32)
                scale_inverse = pl.reg.group_broadcast(group_inverse, lanes=256)
                quant_value = pl.reg.mul(quant_value, scale_inverse, quant_wide_mask)
                quant_value = pl.reg.maximums(quant_value, -448.0, quant_wide_mask)
                quant_value = pl.reg.minimums(quant_value, 448.0, quant_wide_mask)
                fp8 = pl.reg.convert(quant_value, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                packed = pl.reg.interpret_cast(fp8, dtype=pl.UINT32)
                group_codes = pl.reg.interpret_cast(exponent, dtype=pl.UINT32)
                codes = pl.reg.group_broadcast(group_codes, lanes=64)
                first_code = pl.reg.gather_lanes(codes, first_lane)
                second_code = pl.reg.gather_lanes(codes, last_lane)
                second_code = pl.reg.shift_lefts(second_code, 8, quant_full)
                pair = pl.reg.bitwise_or(first_code, second_code)
                code_slot = pl.reg.compares(chunk_lane, pl.cast(quant_chunk, pl.UINT32), quant_full, predicate="eq")
                row_codes = pl.reg.select(code_slot, pair, row_codes)
                # Keep the word offset affine for an aligned UB store.
                payload_offset = quant_row * (Q_LORA // 4) + quant_column // 4
                _payload_written = pl.reg.store(quant_words, payload_offset, packed)
            _row_scales_written = pl.reg.store(row_scales, quant_row * 32, row_codes, code_prefix)

@pl.jit.inline(auto_scope=False)
def _window_postprocess(
    raw: pl.Tile[[WINDOW_ROW_TILE * WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[WINDOW_ROW_TILE * 32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[WINDOW_ROW_TILE * 32], pl.FP32, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
):
    packed = pl.tile.create([WINDOW_ROW_TILE * WINDOW_HEAD_DIM], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    factors = pl.tile.create([WINDOW_ROW_TILE * 8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    rounded_rows = pl.tile.create([WINDOW_ROW_TILE * WINDOW_HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    inverse_tiles = pl.tile.create([WINDOW_ROW_TILE * 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    expanded = pl.tile.create([WINDOW_ROW_TILE * WINDOW_HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        for prepare_row in pl.hardware_loop(rows):
            for prepare_chunk in pl.hardware_loop(WINDOW_HEAD_DIM // 128):
                prepare_offset = prepare_row * WINDOW_HEAD_DIM + prepare_chunk * 128
                prepare_source = pl.reg.load(raw, prepare_offset, lanes=128)
                prepare_value = pl.reg.convert(prepare_source, dtype=pl.FP32)
                _expanded = pl.reg.store(expanded, prepare_offset, prepare_value)

    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(rows):
            partials = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            for chunk in pl.hardware_loop(4):
                left = pl.reg.load(expanded, row * WINDOW_HEAD_DIM + chunk * 64, lanes=64)
                right = pl.reg.load(expanded, row * WINDOW_HEAD_DIM + 256 + chunk * 64, lanes=64)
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
            _variance_written = pl.reg.store(inverse_tiles, row * 64, variance, full)

    with pl.reg_scope():
        correction_full = pl.reg.full_mask(lanes=64)
        correction_one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for correction_row in pl.hardware_loop(rows):
            correction_variance = pl.reg.load(inverse_tiles, correction_row * 64, lanes=64)
            reciprocal = pl.reg.div(correction_one, correction_variance, correction_full)
            root = pl.reg.sqrt(reciprocal, correction_full)
            product = pl.reg.mul(pl.reg.muls(correction_variance, -0.5, correction_full), root, correction_full)
            three_halves = pl.reg.broadcast(1.5, lanes=64, dtype=pl.FP32)
            factor = pl.reg.mula(three_halves, product, root, correction_full)
            inverse = pl.reg.mul(root, factor, correction_full)
            negative_variance = pl.reg.muls(correction_variance, -1.0, correction_full)
            correction = pl.reg.mula(correction_one, negative_variance, reciprocal, correction_full)
            negative_inverse = pl.reg.muls(inverse, -1.0, correction_full)
            error = pl.reg.mula(reciprocal, negative_inverse, inverse, correction_full)
            correction = pl.reg.mula(correction, correction_variance, error, correction_full)
            correction = pl.reg.mul(correction, inverse, correction_full)
            half = pl.reg.broadcast(0.5, lanes=64, dtype=pl.FP32)
            inverse = pl.reg.mula(inverse, correction, half, correction_full)
            variance_bits = pl.reg.interpret_cast(correction_variance, dtype=pl.UINT32)
            is_infinite = pl.reg.compares(variance_bits, 2139095040, correction_full, predicate="eq")
            is_zero = pl.reg.compares(variance_bits, 0, correction_full, predicate="eq")
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            infinity_bits = pl.reg.broadcast(2139095040, lanes=64, dtype=pl.UINT32)
            infinity = pl.reg.interpret_cast(infinity_bits, dtype=pl.FP32)
            inverse = pl.reg.select(is_infinite, zero, inverse)
            inverse = pl.reg.select(is_zero, infinity, inverse)
            _inverses_written = pl.reg.store(inverse_tiles, correction_row * 64, inverse, correction_full)

    with pl.reg_scope():
        rope_full = pl.reg.full_mask(lanes=64)
        rope_lower = pl.reg.active_mask(32, lanes=64)
        for rope_row in pl.hardware_loop(rows):
            rope_inverse = pl.reg.load(inverse_tiles, rope_row * 64, lanes=64)
            cos = pl.reg.load(cosine, rope_row * 32, lanes=64)
            sin = pl.reg.load(sine, rope_row * 32, lanes=64)
            for segment in pl.hardware_loop(WINDOW_HEAD_DIM // 64 - 1):
                offset = rope_row * WINDOW_HEAD_DIM + segment * 64
                value = pl.reg.load(expanded, offset, lanes=64)
                gain = pl.reg.convert(pl.reg.load(weight, segment * 64, lanes=64), dtype=pl.FP32)
                normalized = pl.reg.mul(pl.reg.mul(value, rope_inverse, rope_full), gain, rope_full)
                bf = pl.reg.convert(normalized, dtype=pl.BF16, rounding="R", saturate=False)
                _stored_prefix = pl.reg.store(rounded_rows, offset, bf, rope_full)
            offset = rope_row * WINDOW_HEAD_DIM + (WINDOW_HEAD_DIM // 64 - 1) * 64
            value = pl.reg.load(expanded, offset, lanes=64)
            gain = pl.reg.convert(pl.reg.load(weight, (WINDOW_HEAD_DIM // 64 - 1) * 64, lanes=64), dtype=pl.FP32)
            normalized = pl.reg.mul(pl.reg.mul(value, rope_inverse, rope_full), gain, rope_full)
            bf = pl.reg.convert(normalized, dtype=pl.BF16, rounding="R", saturate=False)
            value = pl.reg.convert(bf, dtype=pl.FP32)
            even, odd = pl.reg.dintlv(value, value, rope_full)
            real = pl.reg.sub(pl.reg.mul(even, cos, rope_lower), pl.reg.mul(odd, sin, rope_lower), rope_lower)
            imag = pl.reg.add(pl.reg.mul(even, sin, rope_lower), pl.reg.mul(odd, cos, rope_lower), rope_lower)
            rotated, _unused = pl.reg.intlv(real, imag, rope_full)
            bf = pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False)
            _stored_tail = pl.reg.store(rounded_rows, offset, bf, rope_full)

    with pl.reg_scope():
        encode_mask = pl.reg.full_mask(lanes=64)
        group_mask = pl.reg.full_mask(lanes=2)
        first_index = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        last_lane = pl.reg.broadcast(63, lanes=64, dtype=pl.UINT32)
        scale_words = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        for encode_row in pl.hardware_loop(rows):
            for encode_segment in pl.hardware_loop(WINDOW_HEAD_DIM // 64):
                encode_offset = encode_row * WINDOW_HEAD_DIM + encode_segment * 64
                rounded_value = pl.reg.load(rounded_rows, encode_offset, lanes=64)
                encode_value = pl.reg.convert(rounded_value, dtype=pl.FP32)
                magnitude = pl.reg.abs(encode_value, encode_mask)
                # Compute one scale per 32 values before broadcasting it to the payload lanes.
                group_max = pl.reg.reduce_max(magnitude, encode_mask, group_size=32)
                group_scale = pl.reg.muls(pl.reg.maximums(group_max, 1.0e-4, group_mask), 1.0 / 448.0, group_mask)
                scale_exponent_bits = pl.reg.interpret_cast(group_scale, dtype=pl.INT32)
                rounded_bits = pl.reg.adds(scale_exponent_bits, 8388607, group_mask)
                exponent = pl.reg.shift_rights(rounded_bits, 23, group_mask)
                power_bits = pl.reg.shift_lefts(exponent, 23, group_mask)
                group_scale = pl.reg.interpret_cast(power_bits, dtype=pl.FP32)
                scale = pl.reg.group_broadcast(group_scale, lanes=64)
                quantized = pl.reg.div(encode_value, scale, encode_mask)
                fp8 = pl.reg.convert(quantized, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                bytes8 = pl.reg.interpret_cast(fp8, dtype=pl.UINT8)
                _packed = pl.reg.store(packed, encode_offset, bytes8)
                # Pack two BF16 scale codes per segment.
                scale_bits = pl.reg.interpret_cast(scale, dtype=pl.UINT32)
                high_bits = pl.reg.gather_lanes(scale_bits, last_lane)
                low_bits = pl.reg.shift_rights(scale_bits, 16, encode_mask)
                codes = pl.reg.bitwise_or(low_bits, high_bits, encode_mask)
                code_index = encode_row * 8 + encode_segment
                before = pl.reg.active_mask(code_index, lanes=64)
                through = pl.reg.active_mask(code_index + 1, lanes=64)
                code_lane = pl.reg.mask_xor(before, through)
                code_word = pl.reg.gather_lanes(codes, first_index)
                scale_words = pl.reg.select(code_lane, code_word, scale_words)
        _factors = pl.reg.store(factors, 0, scale_words)
    return packed, factors


@pl.jit.inline(auto_scope=False)
def _publish_query_panel(
    normalized: pl.Tile[[MX_M_TILE * Q_LORA], pl.BF16, pl.Mem.Vec],
    words: pl.Tile[[MX_M_TILE * Q_LORA // 4], pl.UINT32, pl.Mem.Vec],
    row_codes: pl.Tile[[MX_M_TILE * 32], pl.UINT32, pl.Mem.Vec],
    payload: pl.Tensor, scales: pl.Tensor,
    row: pl.Scalar[pl.INDEX], begin: pl.constexpr, extent: pl.constexpr, rows: pl.constexpr,
):
    _q_norm_quant_rows(normalized, words, row_codes, MX_M_TILE, True, begin, extent)
    q_bytes = pl.reinterpret_view(words, pl.INT8, shape=[MX_M_TILE, Q_LORA])
    q = pl.reinterpret_view(q_bytes, pl.FP8E4M3FN)
    value = pl.tile.slice(q, [MX_M_TILE, extent], [0, begin])
    _payload = pl.store(value, [row, begin], payload)
    pairs_per_row = extent // 64
    pair_shift = 2 + extent // 512
    row_pairs = pl.reinterpret_view(row_codes, pl.UINT16, shape=[MX_M_TILE * 64])
    pairs = pl.create_tile([MX_M_TILE * (Q_LORA - FIRST_K) // 64], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        local_row = pl.reg.shift_rights(lane, pl.cast(pair_shift, pl.INT16), full)
        pair_mask = pl.reg.broadcast(pl.cast(pairs_per_row - 1, pl.UINT16), lanes=128, dtype=pl.UINT16)
        pair = pl.reg.bitwise_and(lane, pair_mask)
        row_offset = pl.reg.shift_lefts(local_row, 6, full)
        pair_offset = pl.reg.shift_lefts(pair, 1, full)
        index = pl.reg.add(row_offset, pair_offset, full)
        if extent == FIRST_K:
            mask = pl.reg.active_mask(MX_M_TILE * pairs_per_row, lanes=128)
            values = pl.reg.gather(row_pairs, index, mask)
            _first = pl.reg.store(pairs, 0, values, mask)
        else:
            for band in pl.hardware_loop(MX_M_TILE * pairs_per_row // 128):
                values = pl.reg.gather(row_pairs, index, full, base_offset=band * (128 // pairs_per_row) * 64)
                _rest = pl.reg.store(pairs, band * 128, values)
    scale_bytes = pl.reinterpret_view(pairs, pl.UINT8, shape=[1, MX_M_TILE * (Q_LORA - FIRST_K) // 32])
    codes = pl.reinterpret_view(scale_bytes, pl.FP8E8M0)
    # Keep the first and tail windows contiguous, with exponent pairs grouped by row.
    _scales = pl.store(pl.tile.slice(codes, [1, MX_M_TILE * extent // 32], [0, 0]), [0, begin * rows // 32 + row * extent // 32], scales)


@pl.jit.inline(auto_scope=False)
def _normalize_query(
    projected: pl.Tensor, weights: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor,
    block: pl.Scalar[pl.INDEX], rows: pl.constexpr,
):
    """Publish the first 256 latent columns before normalizing the remainder."""
    if block < rows // MX_M_TILE:
        gamma_bytes = pl.tensor.view(weights, [2 * Q_LORA], offsets=[GAMMA_OFFSET])
        gamma_raw = pl.load(gamma_bytes, [0], [2 * Q_LORA], target_memory=pl.Mem.Vec)
        gamma = pl.tile.reinterpret_view(gamma_raw, pl.BF16)
        row = block * MX_M_TILE
        source = pl.load(projected, [row, 0], [MX_M_TILE, Q_LORA], target_memory=pl.Mem.Vec)
        expanded = pl.create_tile([MX_M_TILE * Q_LORA], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        norm = pl.create_tile([MX_M_TILE * Q_LORA], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        words = pl.create_tile([MX_M_TILE * Q_LORA // 4], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
        row_codes = pl.create_tile([MX_M_TILE * 32], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
        _q_prepare_norm(source, expanded, inverse, MX_M_TILE, True)
        _q_apply_norm(gamma, norm, expanded, inverse, MX_M_TILE, 0, FIRST_K)
        _publish_query_panel(norm, words, row_codes, payload, scales, row, 0, FIRST_K, rows)
        pl.system.set_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.MTE3)
        _q_apply_norm(gamma, norm, expanded, inverse, MX_M_TILE, FIRST_K, Q_LORA - FIRST_K)
        _publish_query_panel(norm, words, row_codes, payload, scales, row, FIRST_K, Q_LORA - FIRST_K, rows)
    else:
        pl.system.set_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.MTE3)


@pl.jit.inline(auto_scope=False)
def _native_cache(
    projected: pl.Tensor, weight: pl.Tensor, angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor,
    cache: pl.Tensor,
    lane: pl.Scalar[pl.INDEX], vector_count: pl.Scalar[pl.INDEX], rows: pl.constexpr,
):
    """Normalize and rotate KV, then emit the native 528-byte rows."""
    gain = pl.load(weight, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
    slot_count = pl.tensor.dim(cache, 0) * PAGE_ROWS
    cache_flat = pl.tensor.view(cache, [slot_count, CACHE_BYTES])
    for chunk in pl.range(lane, rows // WINDOW_ROW_TILE, vector_count):
        row = chunk * WINDOW_ROW_TILE
        kv = pl.load(projected, [row, Q_LORA], [WINDOW_ROW_TILE, HEAD_DIM], target_memory=pl.Mem.Vec)
        c = pl.tile.create([WINDOW_ROW_TILE, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        s = pl.tile.create([WINDOW_ROW_TILE, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        for index in pl.range(WINDOW_ROW_TILE):
            slot = pl.cast(pl.read(slots, [row + index]), pl.INDEX)
            angle_row = 0
            if slot >= 0 and slot < slot_count:
                angle_row = pl.cast(pl.read(row_ids, [row + index]), pl.INDEX)
            c = pl.tile.gather_row(c, angles, [index, 0], [angle_row, 0], [WINDOW_ROW_TILE, 32], valid_shape=[1, 32])
            s = pl.tile.gather_row(s, angles, [index, 0], [angle_row, 32], [WINDOW_ROW_TILE, 32], valid_shape=[1, 32])
        raw = pl.reshape(kv, [WINDOW_ROW_TILE * HEAD_DIM])
        cos_flat = pl.reshape(c, [WINDOW_ROW_TILE * 32])
        sin_flat = pl.reshape(s, [WINDOW_ROW_TILE * 32])
        data, factors = _window_postprocess(raw, gain, cos_flat, sin_flat, WINDOW_ROW_TILE)
        words = pl.reinterpret_view(factors, pl.UINT16, shape=[WINDOW_ROW_TILE * 16])
        output = pl.create_tile([WINDOW_ROW_TILE * 544], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            payload_mask = pl.reg.full_mask(lanes=256)
            word_mask = pl.reg.active_mask(16, lanes=128)
            for index in pl.hardware_loop(WINDOW_ROW_TILE):
                src = index * HEAD_DIM
                dst = index * 544
                first = pl.reg.load(data, src, lanes=256)
                second = pl.reg.load(data, src + 256, lanes=256)
                _first = pl.reg.store(output, dst, first, payload_mask)
                _second = pl.reg.store(output, dst + 256, second, payload_mask)
                original = pl.reg.load(words, index * 16, lanes=128)
                exponents = pl.reg.shift_rights(original, 7, word_mask)
                bytes8 = pl.reg.convert(exponents, dtype=pl.UINT8, saturate=False)
                _codes = pl.reg.store(output, dst + HEAD_DIM, bytes8, word_mask)
        output_rows = pl.reshape(output, [WINDOW_ROW_TILE, 544])
        for index in pl.range(WINDOW_ROW_TILE):
            slot = pl.cast(pl.read(slots, [row + index]), pl.INDEX)
            if slot >= 0 and slot < slot_count:
                entry = pl.tile.slice(output_rows, [1, 544], [index, 0], valid_shape=[1, CACHE_BYTES])
                _stored = pl.store(entry, [slot, 0], cache_flat)
    return cache


@pl.jit.incore(level=pl.Level.AIC)
def _qkv_cube(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, qb_payload: pl.Tensor, qb_scale: pl.Tensor,
    down: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, up_m_tile: pl.constexpr,
):
    """Run both GEMMs and order the intermediate GM buffers with events."""
    cube = pl.tile.get_block_idx()
    cores = pl.tile.get_block_num()
    workspace: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, rows * (Q_LORA - FIRST_K), pinned=True)
    if True:
        weight_offset = 0
        scale_offset = DOWN_SCALE_OFFSET
    else:
        weight_offset = UP_OFFSET
        scale_offset = UP_SCALE_OFFSET
    weight_bytes = pl.tensor.view(weights, [1792 * 5120], offsets=[weight_offset])
    wkv = pl.tensor.view(weight_bytes, [1792, 5120])
    scale_bytes = pl.tensor.view(weights, [1792 * (5120 // 32)], offsets=[scale_offset])
    wkv_scale = pl.tensor.view(scale_bytes, [5120 // 64, 2 * 1792])
    panel_k = 2 * 128
    groups = 128 // 32
    scale_width = 5120 // 32
    width = 1792
    if not True:
        # The Down phase has drained. Reuse its L1 payload region for all Q-A rows.
        resident_a: pl.Tile[
            [128, 5120], pl.FP8E4M3FN, pl.MemRef(workspace, 0, 128 * 5120), pl.Mem.Mat,
        ] = pl.load(payload, [0, 0], [128, 5120], target_memory=pl.Mem.Mat)
        a_scales = pl.tensor.view(scales, [128, 5120 // 32], layout=pl.MX_A_ZZ)
        resident_sa = pl.load(a_scales, [0, 0], [128, 5120 // 32], target_memory=pl.Mem.Mat)
    columns = width // 112
    tasks = ((256 + 128 - 1) // 128) * columns
    for task in pl.range(cube, tasks, cores):
        row = task // columns * 128
        col = task % columns * 112
        valid_rows = pl.min(128, 256 - row)
        # ND-to-NZ packs K-major INT16 exponent pairs into 16-lane L1 boxes.
        packed_b: pl.Tile[
            [(5120 + 1023) // 1024 * 16, 2 * 128], pl.UINT8, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
        ] = pl.load(
            wkv_scale, [0, 2 * col], [(5120 + 1023) // 1024 * 16, 2 * 128],
            valid_shape=[5120 // 64, 2 * 112], target_memory=pl.Mem.Mat,
        )
        full_sb: pl.Tile[
            [(5120 + 1023) // 1024 * 32, 128], pl.FP8E8M0, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
        ] = pl.tile.create([(5120 + 1023) // 1024 * 32, 128], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
        valid_sb = pl.set_validshape(full_sb, 5120 // 32, 112)
        if True:
            packed_a: pl.Tile[[5120 // 64, 128], pl.INT16, pl.MemRef("packed_a_scale"), pl.Mem.Mat] = pl.load(
                scales, [0, row], [5120 // 64, 128], target_memory=pl.Mem.Mat,
            )
            full_sa: pl.Tile[
                [128, 5120 // 32], pl.FP8E8M0, pl.MemRef("packed_a_scale"), pl.Mem.Mat,
                pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
            ] = pl.tile.create([128, 5120 // 32], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
            acc_seed = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            acc = pl.set_validshape(acc_seed, 128, 112)
            for slot in pl.unroll(2):
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            for cycle in pl.range(5120 // (4 * 256)):
                # Keep four payload panels per operand in contiguous L1 slots.
                if cycle > 0:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                k = cycle * (4 * 256)
                a0: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef(workspace, 0 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.load(payload, [row, k], [128, 256], target_memory=pl.Mem.Mat)
                b0_nk_bytes: pl.Tile[[128, 256], pl.UINT8, pl.MemRef(workspace, 4 * 256 * 128 + 0 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.load(
                    wkv, [col, k], [128, 256], valid_shape=[112, 256], target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                b0_nk: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef(workspace, 4 * 256 * 128 + 0 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.tile.create(
                    [128, 256], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                b0 = pl.tile.transpose_view(pl.set_validshape(b0_nk, 112, 256))
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                if cycle > 0:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                k = cycle * (4 * 256) + 256
                a1: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef(workspace, 1 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.load(payload, [row, k], [128, 256], target_memory=pl.Mem.Mat)
                b1_nk_bytes: pl.Tile[[128, 256], pl.UINT8, pl.MemRef(workspace, 4 * 256 * 128 + 1 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.load(
                    wkv, [col, k], [128, 256], valid_shape=[112, 256], target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                b1_nk: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef(workspace, 4 * 256 * 128 + 1 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.tile.create(
                    [128, 256], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                b1 = pl.tile.transpose_view(pl.set_validshape(b1_nk, 112, 256))
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                if cycle > 0:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                k = cycle * (4 * 256) + 2 * 256
                a2: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef(workspace, 2 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.load(payload, [row, k], [128, 256], target_memory=pl.Mem.Mat)
                b2_nk_bytes: pl.Tile[[128, 256], pl.UINT8, pl.MemRef(workspace, 4 * 256 * 128 + 2 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.load(
                    wkv, [col, k], [128, 256], valid_shape=[112, 256], target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                b2_nk: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef(workspace, 4 * 256 * 128 + 2 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.tile.create(
                    [128, 256], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                b2 = pl.tile.transpose_view(pl.set_validshape(b2_nk, 112, 256))
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
                if cycle > 0:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                k = cycle * (4 * 256) + 3 * 256
                a3: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef(workspace, 3 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.load(payload, [row, k], [128, 256], target_memory=pl.Mem.Mat)
                b3_nk_bytes: pl.Tile[[128, 256], pl.UINT8, pl.MemRef(workspace, 4 * 256 * 128 + 3 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.load(
                    wkv, [col, k], [128, 256], valid_shape=[112, 256], target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                b3_nk: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef(workspace, 4 * 256 * 128 + 3 * 128 * 256, 128 * 256), pl.Mem.Mat] = pl.tile.create(
                    [128, 256], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                b3 = pl.tile.transpose_view(pl.set_validshape(b3_nk, 112, 256))
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 3, core_type=pl.KernelType.AIC)
                for bank in pl.unroll(4):
                    a, b = a0, b0
                    if bank == 1:
                        a, b = a1, b1
                    elif bank == 2:
                        a, b = a2, b2
                    elif bank == 3:
                        a, b = a3, b3
                    slot = bank % 2
                    k_group = (cycle * 4 + bank) * (256 // 32)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                    left: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("left_l0_ring", slots=2)[slot], pl.Mem.Left] = pl.tile.extract(a, 0, 0, [128, 256], target_memory=pl.Mem.Left)
                    # A5 derives the MX scale address from the payload address divided by 16.
                    left_scale: pl.Tile[[128, 256 // 32], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2 * slot], pl.Mem.LeftScale] = pl.tile.extract(full_sa, 0, k_group, [128, 256 // 32], target_memory=pl.Mem.LeftScale)
                    right: pl.Tile[[256, 128], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[slot], pl.Mem.Right] = pl.tile.extract(b, 0, 0, [256, 128], target_memory=pl.Mem.Right)
                    right_scale: pl.Tile[[256 // 32, 128], pl.FP8E8M0, pl.MemRef("kv_decode_right_scale", slots=3)[2 * slot], pl.Mem.RightScale] = pl.tile.extract(valid_sb, k_group, 0, [256 // 32, 128], target_memory=pl.Mem.RightScale)
                    if cycle + 1 < 5120 // (4 * 256):
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, slot, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, slot, core_type=pl.KernelType.AIC)
                    if bank == 0 and cycle == 0:
                        acc = pl.matmul_mx(left, left_scale, right, right_scale)
                    else:
                        acc = pl.matmul_mx_acc(acc, left, left_scale, right, right_scale)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            for slot in pl.unroll(2):
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
        else:
            acc = pl.tile.create([128, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            b_nk_bytes: pl.Tile[[128, 2 * 128], pl.UINT8, pl.MemRef("kv_panel_b", slots=2)[0], pl.Mem.Mat] = pl.load(
                wkv, [col, 0], [128, 2 * 128], target_memory=pl.Mem.Mat,
                cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            b_nk: pl.Tile[[128, 2 * 128], pl.FP8E4M3FN, pl.MemRef("kv_panel_b", slots=2)[0], pl.Mem.Mat] = pl.tile.create(
                [128, 2 * 128], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
            )
            b = pl.tile.transpose_view(b_nk)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            for slot in pl.unroll(UP_BANKS):
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            # Load the next panel while the cube consumes the current bank.
            for step in pl.unroll(5120 // (2 * 128)):
                bank = step % 2
                next_bank = (step + 1) % 2
                next_b = b
                if step + 1 < 5120 // (2 * 128):
                    if step > 0:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, next_bank, core_type=pl.KernelType.AIC)
                    next_k = (step + 1) * panel_k
                    next_b_nk_bytes: pl.Tile[[128, 2 * 128], pl.UINT8, pl.MemRef("kv_panel_b", slots=2)[next_bank], pl.Mem.Mat] = pl.load(
                        wkv, [col, next_k], [128, 2 * 128], target_memory=pl.Mem.Mat,
                        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    next_b_nk: pl.Tile[[128, 2 * 128], pl.FP8E4M3FN, pl.MemRef("kv_panel_b", slots=2)[next_bank], pl.Mem.Mat] = pl.tile.create(
                        [128, 2 * 128], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                    )
                    next_b = pl.tile.transpose_view(next_b_nk)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, next_bank, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                for half in pl.unroll(2):
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, half % UP_BANKS, core_type=pl.KernelType.AIC)
                    if half == 0:
                        left: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("left_l0_ring", slots=2)[0], pl.Mem.Left] = pl.tile.extract(resident_a, 0, step * panel_k, [128, 128], target_memory=pl.Mem.Left)
                        right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                    else:
                        left: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("left_l0_ring", slots=2)[1], pl.Mem.Left] = pl.tile.extract(resident_a, 0, step * panel_k + 128, [128, 128], target_memory=pl.Mem.Left)
                        right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                    k_group = (step * 2 + half) * groups
                    left_scale = pl.tile.extract(resident_sa, 0, k_group, [128, 128 // 32], target_memory=pl.Mem.LeftScale)
                    right_scale = pl.tile.extract(full_sb, k_group, 0, [128 // 32, 128], target_memory=pl.Mem.RightScale)
                    if half == 1 and step + 2 < 5120 // (2 * 128):
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, half % UP_BANKS, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, half % UP_BANKS, core_type=pl.KernelType.AIC)
                    if step == 0 and half == 0:
                        acc = pl.tile.matmul_mx(left, left_scale, right, right_scale, acc_phase=pl.AccPhase.Partial)
                    elif step + 1 == 5120 // (2 * 128) and half == 1:
                        acc = pl.tile.matmul_mx_acc(acc, left, left_scale, right, right_scale, acc_phase=pl.AccPhase.Final)
                        down = pl.store(acc, [row, col], down, st_phase=pl.STPhase.Final)
                    else:
                        acc = pl.tile.matmul_mx_acc(acc, left, left_scale, right, right_scale, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, half % UP_BANKS, core_type=pl.KernelType.AIC)
                b = next_b
            for slot in pl.unroll(UP_BANKS):
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
        if True:
            valid = pl.set_validshape(acc, valid_rows, 112)
            down = pl.store(valid, [row, col], down)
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
    pl.system.wait_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.FIX)
    pl.system.sync_set(1, pipe=pl.PipeType.FIX, ffts_mode=0)
    pl.system.wait_intra_block(QUERY_READY, pipe=pl.PipeType.FIX)
    pl.system.sync_set(2, pipe=pl.PipeType.FIX, ffts_mode=0)
    pl.system.sync_wait(1, pipe=pl.PipeType.MTE2)
    if False:
        up_weight_offset = 0
        up_scale_offset = DOWN_SCALE_OFFSET
    else:
        up_weight_offset = UP_OFFSET
        up_scale_offset = UP_SCALE_OFFSET
    up_weight_bytes = pl.tensor.view(weights, [QUERY_WIDTH * 1280], offsets=[up_weight_offset])
    up_wkv = pl.tensor.view(up_weight_bytes, [QUERY_WIDTH, 1280])
    up_scale_bytes = pl.tensor.view(weights, [QUERY_WIDTH * (1280 // 32)], offsets=[up_scale_offset])
    up_wkv_scale = pl.tensor.view(up_scale_bytes, [1280 // 64, 2 * QUERY_WIDTH])
    up_panel_k = 2 * UP_K_TILE
    up_groups = UP_K_TILE // 32
    up_scale_width = 1280 // 32
    up_width = QUERY_WIDTH
    first_query: pl.Tile[
        [256, FIRST_K], pl.FP8E4M3FN, pl.Mem.Mat,
    ] = pl.load(qb_payload, [0, 0], [256, FIRST_K], target_memory=pl.Mem.Mat)
    resident_tail: pl.Tile[
        [256, 1280 - FIRST_K], pl.FP8E4M3FN, pl.MemRef(workspace, 0, 256 * (1280 - FIRST_K)), pl.Mem.Mat,
    ] = pl.tile.create([256, 1280 - FIRST_K], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    scale_bytes = pl.tensor.view(qb_scale, [rows * (Q_LORA // 32)])
    first_scale_bytes = pl.tensor.view(scale_bytes, [256 * FIRST_K // 32], offsets=[0])
    tail_scale_bytes = pl.tensor.view(
        scale_bytes, [256 * (Q_LORA - FIRST_K) // 32], offsets=[rows * FIRST_K // 32],
    )
    first_scale_gm = pl.tensor.view(first_scale_bytes, [FIRST_K // 32, 256], layout=pl.MX_B_DN)
    tail_scale_gm = pl.tensor.view(tail_scale_bytes, [(Q_LORA - FIRST_K) // 32, 256], layout=pl.MX_B_DN)
    first_scale_nn = pl.load(first_scale_gm, [0, 0], [FIRST_K // 32, 256], target_memory=pl.Mem.Mat)
    first_scales = pl.tile.transpose_view(first_scale_nn)
    tail_scale_nn: pl.Tile[
        [(Q_LORA - FIRST_K) // 32, 256], pl.FP8E8M0, pl.Mem.Mat,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
    ] = pl.tile.create([(Q_LORA - FIRST_K) // 32, 256], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
    up_columns = up_width // UP_N_TILE
    up_tasks = ((256 + 256 - 1) // 256) * up_columns
    for up_task in pl.range(cube, up_tasks, cores):
        up_row = up_task // up_columns * 256
        up_col = up_task % up_columns * UP_N_TILE
        up_valid_rows = pl.min(256, 256 - up_row)
        # ND-to-NZ packs K-major INT16 exponent pairs into 16-lane L1 boxes.
        up_packed_b: pl.Tile[
            [(1280 + 1023) // 1024 * 16, 2 * UP_N_TILE], pl.UINT8, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
        ] = pl.load(
            up_wkv_scale, [0, 2 * up_col], [(1280 + 1023) // 1024 * 16, 2 * UP_N_TILE],
            valid_shape=[1280 // 64, 2 * UP_N_TILE], target_memory=pl.Mem.Mat,
        )
        up_full_sb: pl.Tile[
            [(1280 + 1023) // 1024 * 32, UP_N_TILE], pl.FP8E8M0, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
        ] = pl.tile.create([(1280 + 1023) // 1024 * 32, UP_N_TILE], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
        if False:
            up_packed_a: pl.Tile[[1280 // 64, 256], pl.INT16, pl.MemRef("packed_a_scale"), pl.Mem.Mat] = pl.load(
                qb_scale, [0, up_row], [1280 // 64, 256], target_memory=pl.Mem.Mat,
            )
            up_full_sa: pl.Tile[
                [256, 1280 // 32], pl.FP8E8M0, pl.MemRef("packed_a_scale"), pl.Mem.Mat,
                pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
            ] = pl.tile.create([256, 1280 // 32], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
            up_acc = pl.tile.create([256, UP_N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for up_slot in pl.unroll(2):
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, up_slot, core_type=pl.KernelType.AIC)
            for up_cycle in pl.range(1280 // (4 * UP_K_TILE)):
                # Keep four qb_payload panels per operand in contiguous L1 slots.
                if up_cycle > 0:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                up_k = up_cycle * (4 * UP_K_TILE)
                up_a0: pl.Tile[[256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(workspace, 0 * 256 * UP_K_TILE, 256 * UP_K_TILE), pl.Mem.Mat] = pl.load(qb_payload, [up_row, up_k], [256, UP_K_TILE], target_memory=pl.Mem.Mat)
                up_b0_nk_bytes: pl.Tile[[UP_N_TILE, UP_K_TILE], pl.UINT8, pl.MemRef(workspace, 4 * 256 * UP_K_TILE + 0 * UP_N_TILE * UP_K_TILE, UP_N_TILE * UP_K_TILE), pl.Mem.Mat] = pl.load(
                    up_wkv, [up_col, up_k], [UP_N_TILE, UP_K_TILE], target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                up_b0_nk: pl.Tile[[UP_N_TILE, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(workspace, 4 * 256 * UP_K_TILE + 0 * UP_N_TILE * UP_K_TILE, UP_N_TILE * UP_K_TILE), pl.Mem.Mat] = pl.tile.create(
                    [UP_N_TILE, UP_K_TILE], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                up_b0 = pl.tile.transpose_view(up_b0_nk)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                if up_cycle > 0:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                up_k = up_cycle * (4 * UP_K_TILE) + UP_K_TILE
                up_a1: pl.Tile[[256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(workspace, 1 * 256 * UP_K_TILE, 256 * UP_K_TILE), pl.Mem.Mat] = pl.load(qb_payload, [up_row, up_k], [256, UP_K_TILE], target_memory=pl.Mem.Mat)
                up_b1_nk_bytes: pl.Tile[[UP_N_TILE, UP_K_TILE], pl.UINT8, pl.MemRef(workspace, 4 * 256 * UP_K_TILE + 1 * UP_N_TILE * UP_K_TILE, UP_N_TILE * UP_K_TILE), pl.Mem.Mat] = pl.load(
                    up_wkv, [up_col, up_k], [UP_N_TILE, UP_K_TILE], target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                up_b1_nk: pl.Tile[[UP_N_TILE, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(workspace, 4 * 256 * UP_K_TILE + 1 * UP_N_TILE * UP_K_TILE, UP_N_TILE * UP_K_TILE), pl.Mem.Mat] = pl.tile.create(
                    [UP_N_TILE, UP_K_TILE], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                up_b1 = pl.tile.transpose_view(up_b1_nk)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                if up_cycle > 0:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                up_k = up_cycle * (4 * UP_K_TILE) + 2 * UP_K_TILE
                up_a2: pl.Tile[[256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(workspace, 2 * 256 * UP_K_TILE, 256 * UP_K_TILE), pl.Mem.Mat] = pl.load(qb_payload, [up_row, up_k], [256, UP_K_TILE], target_memory=pl.Mem.Mat)
                up_b2_nk_bytes: pl.Tile[[UP_N_TILE, UP_K_TILE], pl.UINT8, pl.MemRef(workspace, 4 * 256 * UP_K_TILE + 2 * UP_N_TILE * UP_K_TILE, UP_N_TILE * UP_K_TILE), pl.Mem.Mat] = pl.load(
                    up_wkv, [up_col, up_k], [UP_N_TILE, UP_K_TILE], target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                up_b2_nk: pl.Tile[[UP_N_TILE, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(workspace, 4 * 256 * UP_K_TILE + 2 * UP_N_TILE * UP_K_TILE, UP_N_TILE * UP_K_TILE), pl.Mem.Mat] = pl.tile.create(
                    [UP_N_TILE, UP_K_TILE], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                up_b2 = pl.tile.transpose_view(up_b2_nk)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
                if up_cycle > 0:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                up_k = up_cycle * (4 * UP_K_TILE) + 3 * UP_K_TILE
                up_a3: pl.Tile[[256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(workspace, 3 * 256 * UP_K_TILE, 256 * UP_K_TILE), pl.Mem.Mat] = pl.load(qb_payload, [up_row, up_k], [256, UP_K_TILE], target_memory=pl.Mem.Mat)
                up_b3_nk_bytes: pl.Tile[[UP_N_TILE, UP_K_TILE], pl.UINT8, pl.MemRef(workspace, 4 * 256 * UP_K_TILE + 3 * UP_N_TILE * UP_K_TILE, UP_N_TILE * UP_K_TILE), pl.Mem.Mat] = pl.load(
                    up_wkv, [up_col, up_k], [UP_N_TILE, UP_K_TILE], target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                up_b3_nk: pl.Tile[[UP_N_TILE, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef(workspace, 4 * 256 * UP_K_TILE + 3 * UP_N_TILE * UP_K_TILE, UP_N_TILE * UP_K_TILE), pl.Mem.Mat] = pl.tile.create(
                    [UP_N_TILE, UP_K_TILE], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                up_b3 = pl.tile.transpose_view(up_b3_nk)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 3, core_type=pl.KernelType.AIC)
                for up_bank in pl.unroll(4):
                    up_a, up_b = up_a0, up_b0
                    if up_bank == 1:
                        up_a, up_b = up_a1, up_b1
                    elif up_bank == 2:
                        up_a, up_b = up_a2, up_b2
                    elif up_bank == 3:
                        up_a, up_b = up_a3, up_b3
                    up_slot = up_bank % 2
                    up_k_group = (up_cycle * 4 + up_bank) * up_groups
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, up_bank, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, up_slot, core_type=pl.KernelType.AIC)
                    up_left: pl.Tile[[256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("kv_decode_left", slots=2)[up_slot], pl.Mem.Left] = pl.tile.extract(up_a, 0, 0, [256, UP_K_TILE], target_memory=pl.Mem.Left)
                    # A5 derives the MX scale address from the qb_payload address divided by 16.
                    up_left_scale: pl.Tile[[256, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2 * up_slot], pl.Mem.LeftScale] = pl.tile.extract(up_full_sa, 0, up_k_group, [256, UP_K_TILE // 32], target_memory=pl.Mem.LeftScale)
                    up_right: pl.Tile[[UP_K_TILE, UP_N_TILE], pl.FP8E4M3FN, pl.MemRef("kv_decode_right", slots=2)[up_slot], pl.Mem.Right] = pl.tile.extract(up_b, 0, 0, [UP_K_TILE, UP_N_TILE], target_memory=pl.Mem.Right)
                    up_right_scale: pl.Tile[[UP_K_TILE // 32, UP_N_TILE], pl.FP8E8M0, pl.MemRef("kv_decode_right_scale", slots=3)[2 * up_slot], pl.Mem.RightScale] = pl.tile.extract(up_full_sb, up_k_group, 0, [UP_K_TILE // 32, UP_N_TILE], target_memory=pl.Mem.RightScale)
                    if up_cycle + 1 < 1280 // (4 * UP_K_TILE):
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, up_bank, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, up_slot, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, up_slot, core_type=pl.KernelType.AIC)
                    if up_bank == 0 and up_cycle == 0:
                        up_acc = pl.matmul_mx(up_left, up_left_scale, up_right, up_right_scale)
                    else:
                        up_acc = pl.matmul_mx_acc(up_acc, up_left, up_left_scale, up_right, up_right_scale)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, up_slot, core_type=pl.KernelType.AIC)
            for up_slot in pl.unroll(2):
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, up_slot, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
        else:
            up_acc = pl.tile.create([256, UP_N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            up_b_nk_bytes: pl.Tile[[UP_N_TILE, 2 * UP_K_TILE], pl.UINT8, pl.MemRef("kv_panel_b", slots=2)[0], pl.Mem.Mat] = pl.load(
                up_wkv, [up_col, 0], [UP_N_TILE, 2 * UP_K_TILE], target_memory=pl.Mem.Mat,
                cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            up_b_nk: pl.Tile[[UP_N_TILE, 2 * UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("kv_panel_b", slots=2)[0], pl.Mem.Mat] = pl.tile.create(
                [UP_N_TILE, 2 * UP_K_TILE], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
            )
            up_b = pl.tile.transpose_view(up_b_nk)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            for up_slot in pl.unroll(UP_BANKS):
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, up_slot, core_type=pl.KernelType.AIC)
            # Load the next panel while the cube consumes the current up_bank.
            for up_step in pl.unroll(1280 // (2 * UP_K_TILE)):
                if up_step * (2 * UP_K_TILE) == FIRST_K:
                    if up_task == cube:
                        pl.system.sync_wait(2, pipe=pl.PipeType.MTE2)
                        resident_tail: pl.Tile[
                            [256, 1280 - FIRST_K], pl.FP8E4M3FN,
                            pl.MemRef(workspace, 0, 256 * (1280 - FIRST_K)), pl.Mem.Mat,
                        ] = pl.load(qb_payload, [0, FIRST_K], [256, 1280 - FIRST_K], target_memory=pl.Mem.Mat)
                        tail_scale_nn = pl.load(
                            tail_scale_gm, [0, 0], [(Q_LORA - FIRST_K) // 32, 256], target_memory=pl.Mem.Mat,
                        )
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                up_bank = up_step % 2
                up_next_bank = (up_step + 1) % 2
                up_next_b = up_b
                if up_step + 1 < 1280 // (2 * UP_K_TILE):
                    if up_step > 0:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, up_next_bank, core_type=pl.KernelType.AIC)
                    up_next_k = (up_step + 1) * up_panel_k
                    up_next_b_nk_bytes: pl.Tile[[UP_N_TILE, 2 * UP_K_TILE], pl.UINT8, pl.MemRef("kv_panel_b", slots=2)[up_next_bank], pl.Mem.Mat] = pl.load(
                        up_wkv, [up_col, up_next_k], [UP_N_TILE, 2 * UP_K_TILE], target_memory=pl.Mem.Mat,
                        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    up_next_b_nk: pl.Tile[[UP_N_TILE, 2 * UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("kv_panel_b", slots=2)[up_next_bank], pl.Mem.Mat] = pl.tile.create(
                        [UP_N_TILE, 2 * UP_K_TILE], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                    )
                    up_next_b = pl.tile.transpose_view(up_next_b_nk)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, up_next_bank, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, up_bank, core_type=pl.KernelType.AIC)
                for up_half in pl.unroll(2):
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, up_half % UP_BANKS, core_type=pl.KernelType.AIC)
                    if up_half == 0:
                        if up_step * (2 * UP_K_TILE) < FIRST_K:
                            up_left: pl.Tile[[256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("left_l0_ring", slots=2)[0], pl.Mem.Left] = pl.tile.extract(first_query, 0, up_step * up_panel_k, [256, UP_K_TILE], target_memory=pl.Mem.Left)
                        else:
                            up_left: pl.Tile[[256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("left_l0_ring", slots=2)[0], pl.Mem.Left] = pl.tile.extract(resident_tail, 0, up_step * up_panel_k - FIRST_K, [256, UP_K_TILE], target_memory=pl.Mem.Left)
                        up_right: pl.Tile[[UP_K_TILE, UP_N_TILE], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[0], pl.Mem.Right] = pl.tile.extract(up_b, 0, 0, [UP_K_TILE, UP_N_TILE], target_memory=pl.Mem.Right)
                    else:
                        if up_step * (2 * UP_K_TILE) < FIRST_K:
                            up_left: pl.Tile[[256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("left_l0_ring", slots=2)[1], pl.Mem.Left] = pl.tile.extract(first_query, 0, up_step * up_panel_k + UP_K_TILE, [256, UP_K_TILE], target_memory=pl.Mem.Left)
                        else:
                            up_left: pl.Tile[[256, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("left_l0_ring", slots=2)[1], pl.Mem.Left] = pl.tile.extract(resident_tail, 0, up_step * up_panel_k + UP_K_TILE - FIRST_K, [256, UP_K_TILE], target_memory=pl.Mem.Left)
                        up_right: pl.Tile[[UP_K_TILE, UP_N_TILE], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[1], pl.Mem.Right] = pl.tile.extract(up_b, UP_K_TILE, 0, [UP_K_TILE, UP_N_TILE], target_memory=pl.Mem.Right)
                    up_k_group = (up_step * 2 + up_half) * up_groups
                    if up_step * (2 * UP_K_TILE) < FIRST_K:
                        up_left_scale = pl.tile.extract(first_scales, 0, up_k_group, [256, UP_K_TILE // 32], target_memory=pl.Mem.LeftScale)
                    else:
                        tail_scales = pl.tile.transpose_view(tail_scale_nn)
                        up_left_scale = pl.tile.extract(tail_scales, 0, up_k_group - FIRST_K // 32, [256, UP_K_TILE // 32], target_memory=pl.Mem.LeftScale)
                    up_right_scale = pl.tile.extract(up_full_sb, up_k_group, 0, [UP_K_TILE // 32, UP_N_TILE], target_memory=pl.Mem.RightScale)
                    if up_half == 1 and up_step + 2 < 1280 // (2 * UP_K_TILE):
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, up_bank, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, up_half % UP_BANKS, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, up_half % UP_BANKS, core_type=pl.KernelType.AIC)
                    if up_step == 0 and up_half == 0:
                        up_acc = pl.tile.matmul_mx(up_left, up_left_scale, up_right, up_right_scale, acc_phase=pl.AccPhase.Partial)
                    elif up_step + 1 == 1280 // (2 * UP_K_TILE) and up_half == 1:
                        up_acc = pl.tile.matmul_mx_acc(up_acc, up_left, up_left_scale, up_right, up_right_scale, acc_phase=pl.AccPhase.Final)
                        query = pl.store(up_acc, [up_row, up_col], query, st_phase=pl.STPhase.Final)
                    else:
                        up_acc = pl.tile.matmul_mx_acc(up_acc, up_left, up_left_scale, up_right, up_right_scale, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, up_half % UP_BANKS, core_type=pl.KernelType.AIC)
                up_b = up_next_b
            for up_slot in pl.unroll(UP_BANKS):
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, up_slot, core_type=pl.KernelType.AIC)
        if False:
            up_valid = pl.set_validshape(up_acc, up_valid_rows, UP_N_TILE)
            query = pl.store(up_valid, [up_row, up_col], query)
        # Finish this tile before loading the next tile into the same L1 banks.
        if up_task + cores < up_tasks:
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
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
):
    """Publish Q-B's operands before parallel KV normalization and packing."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    subblock = pl.tile.get_subblock_idx()
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    down_event = pl.cast(DOWN_DONE + 16 * subblock, pl.INT32)
    pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
    if subblock == 0:
        _normalize_query(down, weights, qb_payload, qb_scale, block, rows)
        pl.system.set_intra_block(QUERY_READY, pipe=pl.PipeType.MTE3)
    else:
        cache = _native_cache(down, kv_norm, angles, row_ids, slots, cache, block, workers, rows)
    return cache, qb_payload, qb_scale


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _qkv_group(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor,
    down: pl.InOut[pl.Tensor], qb_payload: pl.InOut[pl.Tensor], qb_scale: pl.InOut[pl.Tensor],
    cache: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, up_m_tile: pl.constexpr,
):
    """Bind the explicitly synchronized Cube and Vector kernels to one task."""
    down, query = _qkv_cube(
        payload, scales, weights, qb_payload, qb_scale, down, query,
        rows, down_m_tile, up_m_tile,
    )
    cache, qb_payload, qb_scale = _qkv_vector(
        down, weights, kv_norm, angles, row_ids, slots, cache, qb_payload, qb_scale, rows,
    )
    return down, qb_payload, qb_scale, cache, query


@pl.jit.inline(auto_scope=False)
def qkv_lora_incore(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor, query: pl.Out[pl.Tensor], cache: pl.InOut[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, up_m_tile: pl.constexpr,
):
    """Launch the two Cube projections and both Vector epilogues as one MIX task."""
    down = pl.create_tensor([rows, DOWN_WIDTH], dtype=pl.BF16)
    qb_payload = pl.create_tensor([rows, Q_LORA], dtype=pl.FP8E4M3FN)
    qb_scale = pl.create_tensor([1, rows * (Q_LORA // 32)], dtype=pl.FP8E8M0)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="qkv_lora_frontend_mix", sync_start=True):
        down, qb_payload, qb_scale, cache, query = _qkv_group(
            payload, scales, weights, kv_norm, angles, row_ids, slots,
            down, qb_payload, qb_scale, cache, query, rows, down_m_tile, up_m_tile,
        )
    return query, cache
