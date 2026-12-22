# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim

"""Packed V4.1 decode QKV MIX kernel for A5 decode tiles."""

from __future__ import annotations

import pypto.language as pl

from config import FLASH as M
from rmsnorm import EPS

D = M.hidden_size
HEAD_DIM = M.head_dim
Q_LORA = M.q_lora_rank
WINDOW_HEAD_DIM = 512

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
UP_K_TILE = 128
UP_BANKS = 2
QKV_CLUSTERS = 32
QKV_TILE_ROWS = 256
DOWN_K_TILE = 256
Q_PANELS = Q_LORA // (2 * UP_K_TILE)


@pl.jit.inline(auto_scope=False)
def _q_transform_panel(
    source: pl.Tile[[band * Q_LORA], pl.BF16, pl.Mem.Vec],  # noqa: F821
    gamma: pl.Tile[[Q_LORA], pl.BF16, pl.Mem.Vec],
    inverse_rows: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    quant_words: pl.Tile[[(band + 1) * Q_LORA // 4], pl.UINT32, pl.Mem.Vec],  # noqa: F821
    begin: pl.constexpr,
    extent: pl.constexpr,
    panel_scales: pl.Tile[[((band * (extent // 64) + 15) // 16 * 16)], pl.UINT16, pl.Mem.Vec],  # noqa: F821
    band: pl.constexpr,
):
    active = band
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
                payload_offset = column // 32 * ((band + 1) * 8) + row * 8
                _payload_written = pl.reg.store(quant_words, payload_offset, packed, block_stride=(band + 1))


@pl.jit.inline(auto_scope=False)
def _kv_transform(
    raw: pl.Tile[[band * HEAD_DIM], pl.BF16, pl.Mem.Vec],  # noqa: F821
    gain: pl.Tile[[HEAD_DIM], pl.BF16, pl.Mem.Vec],
    rope: pl.Tile[[(band + 1) * 64], pl.FP32, pl.Mem.Vec],  # noqa: F821
    output: pl.Tile[[band * 544], pl.UINT8, pl.Mem.Vec],  # noqa: F821
    band: pl.constexpr,
):
    output_pairs = pl.reinterpret_view(output, pl.UINT16, shape=[band * 272])
    # Normalize, rotate and quantize each segment in registers. Payload and
    # exponents go straight to the native 544-byte UB record.
    # Input tiles are read-only and KV payload and exponent stores target disjoint bytes.
    with pl.reg_scope(auto_sync=False):
        rows = band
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
        for row in pl.hardware_loop(band):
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
def _stage_weight(
    dst0: pl.Tile[[up_n_tile // 2, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    dst1: pl.Tile[[up_n_tile // 2, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    dst2: pl.Tile[[up_n_tile // 2, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    dst3: pl.Tile[[up_n_tile // 2, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    packed: pl.Tile[[lane_rows, 256], pl.UINT8, pl.Mem.Vec],  # noqa: F821
    lane: pl.Scalar[pl.INDEX], bank: pl.Scalar[pl.INDEX], lane_rows: pl.constexpr, up_n_tile: pl.constexpr,
    tail: pl.constexpr, wait_slot: pl.constexpr,
):
    raw = pl.reinterpret_view(packed, pl.BF16, shape=[lane_rows * 128])
    nz: pl.Tile[
        [lane_rows, 128], pl.BF16, pl.Mem.Vec,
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
    else:
        destination = bank * 2 + lane
        row_offset = 0
    if wait_slot:
        pl.system.wait_intra_block(pl.cast(bank + 16 * lane, pl.INT32), pipe=pl.PipeType.MTE3)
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
    dst0: pl.Tile[[up_n_tile // 2, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    dst1: pl.Tile[[up_n_tile // 2, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    dst2: pl.Tile[[up_n_tile // 2, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    dst3: pl.Tile[[up_n_tile // 2, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    weights: pl.Tensor, col: pl.Scalar[pl.INDEX], k: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX], bank: pl.Scalar[pl.INDEX], lane_rows: pl.constexpr, up_n_tile: pl.constexpr, tail: pl.constexpr,
    query_width: pl.constexpr,
):
    weight_bytes = pl.tensor.view(weights, [query_width * Q_LORA], offsets=[UP_OFFSET])
    matrix = pl.tensor.view(weight_bytes, [query_width, Q_LORA])
    packed = pl.tile.load(
        matrix, [col + lane * lane_rows, k], [lane_rows, 256], target_memory=pl.Mem.Vec,
        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
    )
    _stage_weight(dst0, dst1, dst2, dst3, packed, lane, bank, lane_rows, up_n_tile, tail, False)


@pl.jit.incore(level=pl.Level.AIC)
def _qkv_cube(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, qb_payload: pl.Tensor, qb_scale: pl.Tensor,
    down: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, down_n_tile: pl.constexpr, up_n_tile: pl.constexpr,
    query_width: pl.constexpr,
):
    """Run both GEMMs and order the intermediate GM buffers with events."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    if rows <= 32:
        narrow_left0: pl.Tile[
            [down_m_tile, 512], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[0], pl.Mem.Left,
        ] = pl.tile.create([down_m_tile, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
        narrow_left1: pl.Tile[
            [down_m_tile, 512], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[1], pl.Mem.Left,
        ] = pl.tile.create([down_m_tile, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
    else:
        down_left0: pl.Tile[
            [down_m_tile, 256], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[0], pl.Mem.Left,
        ] = pl.tile.create([down_m_tile, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
        down_left1: pl.Tile[
            [down_m_tile, 256], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[1], pl.Mem.Left,
        ] = pl.tile.create([down_m_tile, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
    cube = pl.tile.get_block_idx()
    cores = pl.tile.get_block_num()
    weight0: pl.Tile[
        [up_n_tile // 2, 256], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=4)[0], pl.Mem.Mat,
    ] = pl.tile.create([up_n_tile // 2, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    weight1: pl.Tile[
        [up_n_tile // 2, 256], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=4)[1], pl.Mem.Mat,
    ] = pl.tile.create([up_n_tile // 2, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    weight2: pl.Tile[
        [up_n_tile // 2, 256], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=4)[2], pl.Mem.Mat,
    ] = pl.tile.create([up_n_tile // 2, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    weight3: pl.Tile[
        [up_n_tile // 2, 256], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=4)[3], pl.Mem.Mat,
    ] = pl.tile.create([up_n_tile // 2, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
    scale_bytes = pl.tensor.view(weights, [DOWN_WIDTH * (D // 32)], offsets=[DOWN_SCALE_OFFSET])
    # Two bytes per scale pair preserve the packed GM layout in the NZ load.
    wkv_scale = pl.tensor.view(scale_bytes, [D // 64, 2 * DOWN_WIDTH])
    valid_m = pl.tensor.dim(query, 0)
    columns = DOWN_WIDTH // down_n_tile
    tasks = (rows // down_m_tile) * columns
    if rows <= 32:
        # A narrow Down tile fits four K512 panels plus one scale window.
        down_bytes = pl.tensor.view(weights, [DOWN_WIDTH * D], offsets=[0])
        matrix = pl.tensor.view(down_bytes, [DOWN_WIDTH, D])
        if cube < columns:
            col = cube * down_n_tile
            _sa_raw: pl.Tile[[80, down_m_tile], pl.INT16, pl.MemRef("packed_b_scale"), pl.Mem.Mat] = pl.load(
                scales, [0, 0], [80, down_m_tile], valid_shape=[80, valid_m], target_memory=pl.Mem.Mat,
            )
            _sb_raw: pl.Tile[[80, 2 * down_n_tile], pl.UINT8, pl.MemRef("small_sb"), pl.Mem.Mat] = pl.load(
                wkv_scale, [0, 2 * col], [80, 2 * down_n_tile], target_memory=pl.Mem.Mat,
            )
            sa: pl.Tile[
                [down_m_tile, 160], pl.FP8E8M0, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
                pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
            ] = pl.tile.create([down_m_tile, 160], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
            sb: pl.Tile[
                [160, down_n_tile], pl.FP8E8M0, pl.MemRef("small_sb"), pl.Mem.Mat,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
            ] = pl.tile.create([160, down_n_tile], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
            acc = pl.tile.create([down_m_tile, down_n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for step in pl.unroll(D // 512):
                bank = step % 4
                slot = step % 2
                if step >= 4:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank, core_type=pl.KernelType.AIC)
                a: pl.Tile[[down_m_tile, 512], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=5)[bank], pl.Mem.Mat] = pl.load(
                    payload, [0, step * 512], [down_m_tile, 512], valid_shape=[valid_m, 512], target_memory=pl.Mem.Mat,
                )
                a_full = pl.set_validshape(a, down_m_tile, 512)
                raw: pl.Tile[[down_n_tile, 512], pl.UINT8, pl.MemRef("small_b", slots=4)[bank], pl.Mem.Mat] = pl.load(
                    matrix, [col, step * 512], [down_n_tile, 512], target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                weight: pl.Tile[[down_n_tile, 512], pl.FP8E4M3FN, pl.MemRef("small_b", slots=4)[bank], pl.Mem.Mat] = pl.tile.create(
                    [down_n_tile, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                )
                b = pl.tile.transpose_view(weight)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                if step >= 2:
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                if slot == 0:
                    left_dst = narrow_left0
                else:
                    left_dst = narrow_left1
                left = pl.tile.extract_into(left_dst, a_full, 0, 0)
                right: pl.Tile[[512, down_n_tile], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[slot], pl.Mem.Right] = pl.tile.extract(
                    b, 0, 0, [512, down_n_tile], target_memory=pl.Mem.Right,
                )
                left_scale: pl.Tile[[down_m_tile, 16], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2 * slot], pl.Mem.LeftScale] = pl.tile.extract(
                    sa, 0, step * 16, [down_m_tile, 16], target_memory=pl.Mem.LeftScale,
                )
                right_scale: pl.Tile[[16, down_n_tile], pl.FP8E8M0, pl.MemRef("kv_decode_right_scale", slots=3)[2 * slot], pl.Mem.RightScale] = pl.tile.extract(
                    sb, step * 16, 0, [16, down_n_tile], target_memory=pl.Mem.RightScale,
                )
                if step + 4 < D // 512:
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, slot, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, slot, core_type=pl.KernelType.AIC)
                if step == 0:
                    acc = pl.matmul_mx(left, left_scale, right, right_scale, acc_phase=pl.AccPhase.Partial)
                elif step == D // 512 - 1:
                    acc = pl.matmul_mx_acc(acc, left, left_scale, right, right_scale, acc_phase=pl.AccPhase.Final)
                    down = pl.store(acc, [0, col], down, st_phase=pl.STPhase.Final)
                else:
                    acc = pl.matmul_mx_acc(acc, left, left_scale, right, right_scale, acc_phase=pl.AccPhase.Partial)
                if step + 2 < D // 512:
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    else:
        for task in pl.range(cube, tasks, cores):
            row = task // columns * down_m_tile
            active_rows = pl.min(down_m_tile, valid_m - row)
            col = task % columns * down_n_tile
            acc = pl.tile.create([down_m_tile, down_n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for slot in pl.unroll(2):
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
            for pair_id in pl.range(3):
                for scale_bank in pl.unroll(2):
                    cycle = pair_id * 2 + scale_bank
                    if cycle < 5:
                        # Keep four payload panels per operand in contiguous L1 slots.
                        if cycle > 0:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                        k = cycle * (4 * 256)
                        a0: pl.Tile[[down_m_tile, 256], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[0], pl.Mem.Mat] = pl.load(payload, [row, k], [down_m_tile, 256], valid_shape=[active_rows, 256], target_memory=pl.Mem.Mat)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                        if cycle >= 2:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + scale_bank, core_type=pl.KernelType.AIC)
                        scale_row = cycle * 16
                        _packed_a: pl.Tile[[16, down_m_tile], pl.INT16, pl.MemRef("down_scale_a", slots=2)[scale_bank], pl.Mem.Mat] = pl.load(
                            scales, [scale_row, row], [16, down_m_tile], valid_shape=[16, active_rows], target_memory=pl.Mem.Mat,
                        )
                        _packed_b: pl.Tile[[16, 2 * down_n_tile], pl.UINT8, pl.MemRef("down_scale_b", slots=2)[scale_bank], pl.Mem.Mat] = pl.load(
                            wkv_scale, [scale_row, 2 * col], [16, 2 * down_n_tile], target_memory=pl.Mem.Mat,
                        )
                        if scale_bank == 0:
                            full_sa: pl.Tile[
                                [down_m_tile, 32], pl.FP8E8M0, pl.MemRef("down_scale_a", slots=2)[0], pl.Mem.Mat,
                                pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
                            ] = pl.tile.create([down_m_tile, 32], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            full_sb: pl.Tile[
                                [32, down_n_tile], pl.FP8E8M0, pl.MemRef("down_scale_b", slots=2)[0], pl.Mem.Mat,
                                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
                            ] = pl.tile.create([32, down_n_tile], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        else:
                            full_sa: pl.Tile[
                                [down_m_tile, 32], pl.FP8E8M0, pl.MemRef("down_scale_a", slots=2)[1], pl.Mem.Mat,
                                pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32),
                            ] = pl.tile.create([down_m_tile, 32], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            full_sb: pl.Tile[
                                [32, down_n_tile], pl.FP8E8M0, pl.MemRef("down_scale_b", slots=2)[1], pl.Mem.Mat,
                                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
                            ] = pl.tile.create([32, down_n_tile], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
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
                                    [down_m_tile, DOWN_K_TILE], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[bank], pl.Mem.Mat,
                                ] = pl.load(payload, [row, k], [down_m_tile, DOWN_K_TILE], valid_shape=[active_rows, DOWN_K_TILE], target_memory=pl.Mem.Mat)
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
                            b = pl.tile.transpose_view(pl.set_validshape(weight_packet, down_n_tile, DOWN_K_TILE))
                            slot = bank % 2
                            k_group = bank * (256 // 32)
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                            if slot == 0:
                                left_dst = down_left0
                            else:
                                left_dst = down_left1
                            a_full = pl.set_validshape(a, down_m_tile, DOWN_K_TILE)
                            left = pl.tile.extract_into(left_dst, a_full, 0, 0)
                            right: pl.Tile[[256, down_n_tile], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[slot], pl.Mem.Right] = pl.tile.extract(b, 0, 0, [256, down_n_tile], target_memory=pl.Mem.Right)
                            if bank == 0:
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4 + scale_bank, core_type=pl.KernelType.AIC)
                            # A5 derives the MX scale address from the payload address divided by 16.
                            left_scale: pl.Tile[[down_m_tile, 256 // 32], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2 * slot], pl.Mem.LeftScale] = pl.tile.extract(full_sa, 0, k_group, [down_m_tile, 256 // 32], target_memory=pl.Mem.LeftScale)
                            right_scale: pl.Tile[[256 // 32, down_n_tile], pl.FP8E8M0, pl.MemRef("kv_decode_right_scale", slots=3)[2 * slot], pl.Mem.RightScale] = pl.tile.extract(full_sb, k_group, 0, [256 // 32, down_n_tile], target_memory=pl.Mem.RightScale)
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
    # TEXTRACT lays out a full physical M in L0A. MAD must use that
    # same pitch for every K panel, including partially filled tiles.
    # A phased store must consume the final MAD result directly. Use an
    # explicit M/FIX handoff when the store needs a narrower valid shape.
    up_scale_offset = UP_OFFSET + query_width * Q_LORA
    up_scale_bytes = pl.tensor.view(weights, [query_width * (Q_LORA // 32)], offsets=[up_scale_offset])
    up_wkv_scale = pl.tensor.view(up_scale_bytes, [Q_LORA // 64, 2 * query_width])
    # The M64 tile leaves room in L1 for two B-scale panels.
    if rows == 64:
        first_packed_b: pl.Tile[
            [32, 2 * up_n_tile], pl.UINT8, pl.MemRef("up_b_ring", slots=2)[0], pl.Mem.Mat,
        ] = pl.load(
            up_wkv_scale, [0, 2 * cube * up_n_tile], [32, 2 * up_n_tile],
            valid_shape=[Q_LORA // 64, 2 * up_n_tile], target_memory=pl.Mem.Mat,
        )
    else:
        first_packed_b: pl.Tile[
            [32, 2 * up_n_tile], pl.UINT8, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
        ] = pl.load(
            up_wkv_scale, [0, 2 * cube * up_n_tile], [32, 2 * up_n_tile],
            valid_shape=[Q_LORA // 64, 2 * up_n_tile], target_memory=pl.Mem.Mat,
        )
    pl.system.wait_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.FIX)
    pl.system.sync_set(1, pipe=pl.PipeType.FIX, ffts_mode=0)
    pl.system.wait_intra_block(QUERY_READY, pipe=pl.PipeType.FIX)
    pl.system.sync_set(2, pipe=pl.PipeType.FIX, ffts_mode=0)
    pl.system.sync_wait(1, pipe=pl.PipeType.MTE2)
    up_panel_k = 2 * UP_K_TILE
    # Each Query panel is already NZ in GM. Copy its contiguous bytes into L1.
    activation_bytes = pl.tensor.view(qb_payload, [Q_PANELS, rows * FIRST_K])
    _first_query: pl.Tile[
        [1, rows * FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[0], pl.Mem.Mat,
    ] = pl.load(activation_bytes, [0, 0], [1, rows * FIRST_K], target_memory=pl.Mem.Mat)
    # MTE2 can run ahead of MTE1. Reserve one event per Q panel, then two for scales.
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    scale_bytes = pl.tensor.view(qb_scale, [rows * (Q_LORA // 32)])
    first_scale_bytes = pl.tensor.view(scale_bytes, [rows * (FIRST_K // 32)], offsets=[0])
    tail_scale_bytes = pl.tensor.view(
        scale_bytes, [rows * ((Q_LORA - FIRST_K) // 32)], offsets=[rows * (FIRST_K // 32)],
    )
    first_scale_gm = pl.tensor.view(first_scale_bytes, [FIRST_K // 32, rows], layout=pl.MX_B_DN)
    tail_scale_gm = pl.tensor.view(tail_scale_bytes, [(Q_LORA - FIRST_K) // 32, rows], layout=pl.MX_B_DN)
    _first_scale_load: pl.Tile[
        [FIRST_K // 32, rows], pl.FP8E8M0,
        pl.MemRef("up_first_scale"), pl.Mem.Mat,
    ] = pl.load(first_scale_gm, [0, 0], [FIRST_K // 32, rows], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
    first_scales = pl.tile.transpose_view(_first_scale_load)
    tail_nn: pl.Tile[
        [(Q_LORA - FIRST_K) // 32, rows], pl.FP8E8M0,
        pl.Mem.Mat,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
    ] = pl.tile.create([(Q_LORA - FIRST_K) // 32, rows], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
    # The V2C packet may be ready before the GM loads of Q and its scale.
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, Q_PANELS, core_type=pl.KernelType.AIC)
    right_bank0 = pl.tile.transpose_view(weight0)
    right_bank1 = pl.tile.transpose_view(weight1)
    right_bank2 = pl.tile.transpose_view(weight2)
    right_bank3 = pl.tile.transpose_view(weight3)
    up_full_tasks = query_width // (QKV_CLUSTERS * up_n_tile) * QKV_CLUSTERS
    up_full_width = up_full_tasks * up_n_tile
    up_tail_n = (query_width - up_full_width) // QKV_CLUSTERS
    up_tasks = (query_width + up_n_tile * QKV_CLUSTERS - 1) // (up_n_tile * QKV_CLUSTERS) * QKV_CLUSTERS
    for slot in pl.unroll(2):
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    for up_task in pl.range(cube, up_tasks, cores):
        if up_tail_n == 0:
            is_tail = False
        else:
            is_tail = up_task >= up_full_tasks
        up_row = 0
        if not is_tail:
            up_col = up_task * up_n_tile
        else:
            up_col = up_full_width + cube * up_tail_n
        sf_ready = Q_PANELS
        if rows == 64:
            sf_bank = (up_task // cores) % 2
            # B-scale uses events 5 and 7. The remaining A-scale panel uses event 6.
            sf_ready = Q_PANELS + 2 * sf_bank
            if up_task >= 2 * cores:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6 + sf_bank, core_type=pl.KernelType.AIC)
            if up_task != cube:
                if not is_tail:
                    _packed_full: pl.Tile[
                        [32, 2 * up_n_tile], pl.UINT8, pl.MemRef("up_b_ring", slots=2)[sf_bank], pl.Mem.Mat,
                    ] = pl.load(
                        up_wkv_scale, [0, 2 * up_col], [32, 2 * up_n_tile],
                        valid_shape=[Q_LORA // 64, 2 * up_n_tile], target_memory=pl.Mem.Mat,
                    )
                else:
                    _packed_tail: pl.Tile[
                        [32, up_n_tile], pl.UINT8, pl.MemRef("up_b_ring", slots=2)[sf_bank], pl.Mem.Mat,
                    ] = pl.load(
                        up_wkv_scale, [0, 2 * up_col], [32, up_n_tile],
                        valid_shape=[Q_LORA // 64, 2 * up_tail_n], target_memory=pl.Mem.Mat,
                    )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, sf_ready, core_type=pl.KernelType.AIC)
            up_full_sb: pl.Tile[
                [(Q_LORA + 1023) // 1024 * 32, up_n_tile], pl.FP8E8M0, pl.MemRef("up_b_ring", slots=2)[sf_bank], pl.Mem.Mat,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
            ] = pl.tile.create([(Q_LORA + 1023) // 1024 * 32, up_n_tile], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
        else:
            if up_task != cube:
                if not is_tail:
                    _packed_full: pl.Tile[
                        [32, 2 * up_n_tile], pl.UINT8, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
                    ] = pl.load(
                        up_wkv_scale, [0, 2 * up_col], [32, 2 * up_n_tile],
                        valid_shape=[Q_LORA // 64, 2 * up_n_tile], target_memory=pl.Mem.Mat,
                    )
                else:
                    _packed_tail: pl.Tile[
                        [32, up_n_tile], pl.UINT8, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
                    ] = pl.load(
                        up_wkv_scale, [0, 2 * up_col], [32, up_n_tile],
                        valid_shape=[Q_LORA // 64, 2 * up_tail_n], target_memory=pl.Mem.Mat,
                    )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, Q_PANELS, core_type=pl.KernelType.AIC)
            up_full_sb: pl.Tile[
                [(Q_LORA + 1023) // 1024 * 32, up_n_tile], pl.FP8E8M0, pl.MemRef("packed_b_scale"), pl.Mem.Mat,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
            ] = pl.tile.create([(Q_LORA + 1023) // 1024 * 32, up_n_tile], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
        if is_tail and up_n_tile == 512:
            # Both AIVs contribute 64 columns to the same physical N128 tile.
            # The full waves have already loaded every Q panel and both scale regions.
            narrow_valid_n = 128
            narrow_seed0 = pl.tile.create([rows, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            narrow_up_acc0 = pl.set_validshape(narrow_seed0, rows, narrow_valid_n)
            for phase in pl.unroll(3):
                if phase == 0:
                    begin, end = 0, 1
                elif phase == 1:
                    begin, end = 1, Q_PANELS - 1
                else:
                    begin, end = Q_PANELS - 1, Q_PANELS
                for step in pl.range(begin, end):
                    k_base = step * up_panel_k
                    activation: pl.Tile[
                        [rows, FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                    ] = pl.tile.create([rows, FIRST_K], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    panel = (up_task // cores + step) % 2
                    # Wait for both halves before extracting the first K128 panel.
                    pl.system.wait_intra_block(pl.cast(4 + panel, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.wait_intra_block(pl.cast(4 + panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    up_left0: pl.Tile[
                        [rows, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[0], pl.Mem.Left,
                    ] = pl.tile.extract(
                        activation, 0, 0, [rows, UP_K_TILE], target_memory=pl.Mem.Left,
                    )
                    k_offset = 0
                    n_offset = 0
                    if panel == 0:
                        narrow_up_right0: pl.Tile[
                            [UP_K_TILE, 128], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[0], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank0, k_offset, 0, [UP_K_TILE, 128], target_memory=pl.Mem.Right,
                        )
                    else:
                        narrow_up_right0: pl.Tile[
                            [UP_K_TILE, 128], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[0], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank2, k_offset, 0, [UP_K_TILE, 128], target_memory=pl.Mem.Right,
                        )
                    # L0 payload copies can issue before the scale DMA completes.
                    if phase == 0:
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, sf_ready, core_type=pl.KernelType.AIC)
                    lhs0 = pl.set_validshape(up_left0, rows, UP_K_TILE)
                    narrow_rhs0 = pl.set_validshape(narrow_up_right0, UP_K_TILE, narrow_valid_n)
                    tail_scales = pl.tile.transpose_view(tail_nn)
                    if phase == 0:
                        up_scale0: pl.Tile[
                            [rows, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[0], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            first_scales, 0, 0, [rows, UP_K_TILE // 32], target_memory=pl.Mem.LeftScale,
                        )
                    else:
                        tail_offset = k_base - FIRST_K
                        up_scale0: pl.Tile[
                            [rows, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[0], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            tail_scales, 0, tail_offset // 32, [rows, UP_K_TILE // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                    narrow_up_right_scale0: pl.Tile[
                        [UP_K_TILE // 32, 128], pl.FP8E8M0, pl.MemRef('kv_decode_right_scale', slots=3)[0], pl.Mem.RightScale,
                    ] = pl.tile.extract(
                        up_full_sb, (k_base + k_offset) // 32, n_offset, [UP_K_TILE // 32, 128],
                        target_memory=pl.Mem.RightScale,
                    )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    if phase == 0:
                        narrow_up_acc0 = pl.matmul_mx(
                            lhs0, up_scale0, narrow_rhs0, narrow_up_right_scale0, acc_phase=pl.AccPhase.Partial,
                        )
                    else:
                        narrow_up_acc0 = pl.matmul_mx_acc(
                            narrow_up_acc0, lhs0, up_scale0, narrow_rhs0, narrow_up_right_scale0, acc_phase=pl.AccPhase.Partial,
                        )
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if phase == 0:
                        up_left1: pl.Tile[
                            [rows, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[1], pl.Mem.Left,
                        ] = pl.tile.extract(
                            activation, 0, UP_K_TILE, [rows, UP_K_TILE], target_memory=pl.Mem.Left,
                        )
                        lhs1 = pl.set_validshape(up_left1, rows, UP_K_TILE)
                        up_scale1: pl.Tile[
                            [rows, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[2], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            first_scales, 0, UP_K_TILE // 32, [rows, UP_K_TILE // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                    else:
                        tail_offset = k_base + UP_K_TILE - FIRST_K
                        up_left1: pl.Tile[
                            [rows, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[1], pl.Mem.Left,
                        ] = pl.tile.extract(
                            activation, 0, UP_K_TILE, [rows, UP_K_TILE], target_memory=pl.Mem.Left,
                        )
                        lhs1 = pl.set_validshape(up_left1, rows, UP_K_TILE)
                        up_scale1: pl.Tile[
                            [rows, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[2], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            tail_scales, 0, tail_offset // 32, [rows, UP_K_TILE // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                    k_offset = UP_K_TILE
                    n_offset = 0
                    if panel == 0:
                        narrow_up_right1: pl.Tile[
                            [UP_K_TILE, 128], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[1], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank0, k_offset, 0, [UP_K_TILE, 128], target_memory=pl.Mem.Right,
                        )
                    else:
                        narrow_up_right1: pl.Tile[
                            [UP_K_TILE, 128], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[1], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank2, k_offset, 0, [UP_K_TILE, 128], target_memory=pl.Mem.Right,
                        )
                    narrow_rhs1 = pl.set_validshape(narrow_up_right1, UP_K_TILE, narrow_valid_n)
                    narrow_up_right_scale1: pl.Tile[
                        [UP_K_TILE // 32, 128], pl.FP8E8M0, pl.MemRef('kv_decode_right_scale', slots=3)[2], pl.Mem.RightScale,
                    ] = pl.tile.extract(
                        up_full_sb, (k_base + k_offset) // 32, n_offset, [UP_K_TILE // 32, 128],
                        target_memory=pl.Mem.RightScale,
                    )
                    pl.system.set_intra_block(pl.cast(panel, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.set_intra_block(pl.cast(panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    if phase == 2:
                        if valid_m == rows:
                            narrow_up_acc0 = pl.matmul_mx_acc(
                                narrow_up_acc0, lhs1, up_scale1, narrow_rhs1, narrow_up_right_scale1, acc_phase=pl.AccPhase.Final,
                            )
                            query = pl.store(narrow_up_acc0, [up_row, up_col], query, st_phase=pl.STPhase.Final)
                        else:
                            narrow_up_acc0 = pl.matmul_mx_acc(
                                narrow_up_acc0, lhs1, up_scale1, narrow_rhs1, narrow_up_right_scale1,
                            )
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                            query = pl.store(pl.set_validshape(narrow_up_acc0, valid_m, narrow_valid_n), [up_row, up_col], query)
                            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    else:
                        narrow_up_acc0 = pl.matmul_mx_acc(
                            narrow_up_acc0, lhs1, up_scale1, narrow_rhs1, narrow_up_right_scale1, acc_phase=pl.AccPhase.Partial,
                        )
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
        else:
            # Each Up panel feeds two equally sized
            # accumulators, and each 256-wide K panel is consumed in two K128 steps.
            valid_n = up_n_tile // 2
            if is_tail:
                valid_n = up_tail_n
            seed0 = pl.tile.create([rows, up_n_tile // 2], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            seed1 = pl.tile.create([rows, up_n_tile // 2], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            up_acc0 = pl.set_validshape(seed0, rows, valid_n)
            up_acc1 = pl.set_validshape(seed1, rows, up_n_tile // 2)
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
                                [1, rows * FIRST_K], pl.FP8E4M3FN,
                                pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                            ] = pl.load(
                                activation_bytes, [step, 0], [1, rows * FIRST_K],
                                target_memory=pl.Mem.Mat,
                            )
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, step, core_type=pl.KernelType.AIC)
                            if step == 1:
                                tail_nn: pl.Tile[
                                    [(Q_LORA - FIRST_K) // 32, rows], pl.FP8E8M0,
                                    pl.Mem.Mat,
                                ] = pl.load(
                                    tail_scale_gm, [0, 0], [(Q_LORA - FIRST_K) // 32, rows],
                                    target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM,
                                )
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, Q_PANELS + 1, core_type=pl.KernelType.AIC)
                    activation: pl.Tile[
                        [rows, FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                    ] = pl.tile.create([rows, FIRST_K], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    panel = (up_task // cores + step) % 2
                    # Fill each K128 A slot together with the first N half. The second half
                    # reuses A after the Cube has released the matching B slot.
                    pl.system.wait_intra_block(pl.cast(4 + panel, pl.INT32), pipe=pl.PipeType.MTE1)
                    if is_tail:
                        pl.system.wait_intra_block(pl.cast(4 + panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    if up_task == cube:
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, step, core_type=pl.KernelType.AIC)
                    up_left0: pl.Tile[
                        [rows, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[0], pl.Mem.Left,
                    ] = pl.tile.extract(
                        activation, 0, 0, [rows, UP_K_TILE], target_memory=pl.Mem.Left,
                    )
                    k_offset = 0
                    n_offset = 0
                    if panel == 0:
                        up_right0: pl.Tile[
                            [UP_K_TILE, up_n_tile // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[0], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank0, k_offset, 0, [UP_K_TILE, up_n_tile // 2], target_memory=pl.Mem.Right,
                        )
                    else:
                        up_right0: pl.Tile[
                            [UP_K_TILE, up_n_tile // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[0], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank2, k_offset, 0, [UP_K_TILE, up_n_tile // 2], target_memory=pl.Mem.Right,
                        )
                    # L0 payload copies can issue before the scale DMA completes.
                    if phase == 0:
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, sf_ready, core_type=pl.KernelType.AIC)
                    elif up_task == cube and step == 1:
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, Q_PANELS + 1, core_type=pl.KernelType.AIC)
                    lhs0 = pl.set_validshape(up_left0, rows, UP_K_TILE)
                    rhs0 = pl.set_validshape(up_right0, UP_K_TILE, valid_n)
                    tail_scales = pl.tile.transpose_view(tail_nn)
                    if phase == 0:
                        up_scale0: pl.Tile[
                            [rows, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[0], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            first_scales, 0, 0, [rows, UP_K_TILE // 32], target_memory=pl.Mem.LeftScale,
                        )
                    else:
                        tail_offset = k_base - FIRST_K
                        up_scale0: pl.Tile[
                            [rows, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[0], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            tail_scales, 0, tail_offset // 32, [rows, UP_K_TILE // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                    up_right_scale0: pl.Tile[
                        [UP_K_TILE // 32, up_n_tile // 2], pl.FP8E8M0, pl.MemRef('kv_decode_right_scale', slots=3)[0], pl.Mem.RightScale,
                    ] = pl.tile.extract(
                        up_full_sb, (k_base + k_offset) // 32, n_offset, [UP_K_TILE // 32, up_n_tile // 2],
                        target_memory=pl.Mem.RightScale,
                    )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    if phase == 0:
                        up_acc0 = pl.matmul_mx(
                            lhs0, up_scale0, rhs0, up_right_scale0, acc_phase=pl.AccPhase.Partial,
                        )
                    else:
                        up_acc0 = pl.matmul_mx_acc(
                            up_acc0, lhs0, up_scale0, rhs0, up_right_scale0, acc_phase=pl.AccPhase.Partial,
                        )
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if phase == 0:
                        up_left1: pl.Tile[
                            [rows, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[1], pl.Mem.Left,
                        ] = pl.tile.extract(
                            activation, 0, UP_K_TILE, [rows, UP_K_TILE], target_memory=pl.Mem.Left,
                        )
                        lhs1 = pl.set_validshape(up_left1, rows, UP_K_TILE)
                        up_scale1: pl.Tile[
                            [rows, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[2], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            first_scales, 0, UP_K_TILE // 32, [rows, UP_K_TILE // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                    else:
                        tail_offset = k_base + UP_K_TILE - FIRST_K
                        up_left1: pl.Tile[
                            [rows, UP_K_TILE], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[1], pl.Mem.Left,
                        ] = pl.tile.extract(
                            activation, 0, UP_K_TILE, [rows, UP_K_TILE], target_memory=pl.Mem.Left,
                        )
                        lhs1 = pl.set_validshape(up_left1, rows, UP_K_TILE)
                        up_scale1: pl.Tile[
                            [rows, UP_K_TILE // 32], pl.FP8E8M0, pl.MemRef('kv_decode_left_scale', slots=3)[2], pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            tail_scales, 0, tail_offset // 32, [rows, UP_K_TILE // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                    k_offset = UP_K_TILE
                    n_offset = 0
                    if panel == 0:
                        up_right1: pl.Tile[
                            [UP_K_TILE, up_n_tile // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[1], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank0, k_offset, 0, [UP_K_TILE, up_n_tile // 2], target_memory=pl.Mem.Right,
                        )
                    else:
                        up_right1: pl.Tile[
                            [UP_K_TILE, up_n_tile // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[1], pl.Mem.Right,
                        ] = pl.tile.extract(
                            right_bank2, k_offset, 0, [UP_K_TILE, up_n_tile // 2], target_memory=pl.Mem.Right,
                        )
                    rhs1 = pl.set_validshape(up_right1, UP_K_TILE, valid_n)
                    up_right_scale1: pl.Tile[
                        [UP_K_TILE // 32, up_n_tile // 2], pl.FP8E8M0, pl.MemRef('kv_decode_right_scale', slots=3)[2], pl.Mem.RightScale,
                    ] = pl.tile.extract(
                        up_full_sb, (k_base + k_offset) // 32, n_offset, [UP_K_TILE // 32, up_n_tile // 2],
                        target_memory=pl.Mem.RightScale,
                    )
                    pl.system.set_intra_block(pl.cast(panel, pl.INT32), pipe=pl.PipeType.MTE1)
                    if is_tail:
                        pl.system.set_intra_block(pl.cast(panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    if phase == 2:
                        if valid_m == rows:
                            up_acc0 = pl.matmul_mx_acc(
                                up_acc0, lhs1, up_scale1, rhs1, up_right_scale1, acc_phase=pl.AccPhase.Final,
                            )
                            query = pl.store(up_acc0, [up_row, up_col], query, st_phase=pl.STPhase.Final)
                        else:
                            up_acc0 = pl.matmul_mx_acc(
                                up_acc0, lhs1, up_scale1, rhs1, up_right_scale1,
                            )
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                            query = pl.store(pl.set_validshape(up_acc0, valid_m, valid_n), [up_row, up_col], query)
                            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    else:
                        up_acc0 = pl.matmul_mx_acc(
                            up_acc0, lhs1, up_scale1, rhs1, up_right_scale1, acc_phase=pl.AccPhase.Partial,
                        )
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if not is_tail:
                        pl.system.wait_intra_block(pl.cast(4 + panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                        k_offset = 0
                        n_offset = up_n_tile // 2
                        if panel == 0:
                            up_right0: pl.Tile[
                                [UP_K_TILE, up_n_tile // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[0], pl.Mem.Right,
                            ] = pl.tile.extract(
                                right_bank1, k_offset, 0, [UP_K_TILE, up_n_tile // 2], target_memory=pl.Mem.Right,
                            )
                        else:
                            up_right0: pl.Tile[
                                [UP_K_TILE, up_n_tile // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[0], pl.Mem.Right,
                            ] = pl.tile.extract(
                                right_bank3, k_offset, 0, [UP_K_TILE, up_n_tile // 2], target_memory=pl.Mem.Right,
                            )
                        up_right_scale0: pl.Tile[
                            [UP_K_TILE // 32, up_n_tile // 2], pl.FP8E8M0, pl.MemRef('kv_decode_right_scale', slots=3)[0], pl.Mem.RightScale,
                        ] = pl.tile.extract(
                            up_full_sb, (k_base + k_offset) // 32, n_offset, [UP_K_TILE // 32, up_n_tile // 2],
                            target_memory=pl.Mem.RightScale,
                        )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        if phase == 0:
                            up_acc1 = pl.matmul_mx(
                                lhs0, up_scale0, up_right0, up_right_scale0, acc_phase=pl.AccPhase.Partial,
                            )
                        else:
                            up_acc1 = pl.matmul_mx_acc(
                                up_acc1, lhs0, up_scale0, up_right0, up_right_scale0,
                                acc_phase=pl.AccPhase.Partial,
                            )
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                        k_offset = UP_K_TILE
                        n_offset = up_n_tile // 2
                        if panel == 0:
                            up_right1: pl.Tile[
                                [UP_K_TILE, up_n_tile // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[1], pl.Mem.Right,
                            ] = pl.tile.extract(
                                right_bank1, k_offset, 0, [UP_K_TILE, up_n_tile // 2], target_memory=pl.Mem.Right,
                            )
                        else:
                            up_right1: pl.Tile[
                                [UP_K_TILE, up_n_tile // 2], pl.FP8E4M3FN, pl.MemRef('right_l0_ring', slots=2)[1], pl.Mem.Right,
                            ] = pl.tile.extract(
                                right_bank3, k_offset, 0, [UP_K_TILE, up_n_tile // 2], target_memory=pl.Mem.Right,
                            )
                        up_right_scale1: pl.Tile[
                            [UP_K_TILE // 32, up_n_tile // 2], pl.FP8E8M0, pl.MemRef('kv_decode_right_scale', slots=3)[2], pl.Mem.RightScale,
                        ] = pl.tile.extract(
                            up_full_sb, (k_base + k_offset) // 32, n_offset, [UP_K_TILE // 32, up_n_tile // 2],
                            target_memory=pl.Mem.RightScale,
                        )
                        pl.system.set_intra_block(pl.cast(panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                        if phase == 2:
                            if valid_m == rows:
                                up_acc1 = pl.matmul_mx_acc(
                                    up_acc1, lhs1, up_scale1, up_right1, up_right_scale1,
                                    acc_phase=pl.AccPhase.Final,
                                )
                                query = pl.store(up_acc1, [up_row, up_col + n_offset], query, st_phase=pl.STPhase.Final)
                            else:
                                up_acc1 = pl.matmul_mx_acc(
                                    up_acc1, lhs1, up_scale1, up_right1, up_right_scale1,
                                )
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                query = pl.store(pl.set_validshape(up_acc1, valid_m, up_n_tile // 2), [up_row, up_col + n_offset], query)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        else:
                            up_acc1 = pl.matmul_mx_acc(
                                up_acc1, lhs1, up_scale1, up_right1, up_right_scale1,
                                acc_phase=pl.AccPhase.Partial,
                            )
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
        if rows == 64:
            if up_task + 2 * cores < up_tasks:
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6 + sf_bank, core_type=pl.KernelType.AIC)
        else:
            # Release the reused L1 B-scale slot after the last MTE1 read.
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7, core_type=pl.KernelType.AIC)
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
    rows: pl.constexpr, down_m_tile: pl.constexpr, down_n_tile: pl.constexpr, up_n_tile: pl.constexpr,
    query_width: pl.constexpr, band: pl.constexpr,
):
    """Publish Q-B's operands before parallel KV normalization and packing."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    subblock = pl.tile.get_subblock_idx()
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    weight0: pl.Tile[
        [up_n_tile // 2, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=4)[0], pl.Mem.Mat,
    ] = pl.tile.create([up_n_tile // 2, 128], pl.BF16, target_memory=pl.Mem.Mat)
    weight1: pl.Tile[
        [up_n_tile // 2, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=4)[1], pl.Mem.Mat,
    ] = pl.tile.create([up_n_tile // 2, 128], pl.BF16, target_memory=pl.Mem.Mat)
    weight2: pl.Tile[
        [up_n_tile // 2, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=4)[2], pl.Mem.Mat,
    ] = pl.tile.create([up_n_tile // 2, 128], pl.BF16, target_memory=pl.Mem.Mat)
    weight3: pl.Tile[
        [up_n_tile // 2, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=4)[3], pl.Mem.Mat,
    ] = pl.tile.create([up_n_tile // 2, 128], pl.BF16, target_memory=pl.Mem.Mat)
    if rows > 32:
        # Keep both literal slot bindings in this scope so the two panels share one allocation.
        down_weight_bytes = pl.tensor.view(weights, [DOWN_WIDTH * D], offsets=[0])
        down_weights = pl.tensor.view(down_weight_bytes, [DOWN_WIDTH, D])
        down_tiles_n = DOWN_WIDTH // down_n_tile
        down_tasks = (rows // down_m_tile) * down_tiles_n
        for task in pl.range(block, down_tasks, workers):
            col = (task % down_tiles_n) * down_n_tile
            lane_row = col + subblock * (down_n_tile // 2)
            for pair in pl.range(D // (2 * DOWN_K_TILE)):
                step = 2 * pair
                bank0 = step % 4
                raw0 = pl.tile.load(
                    down_weights, [lane_row, step * DOWN_K_TILE], [(down_n_tile // 2), DOWN_K_TILE],
                    target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                raw1 = pl.tile.load(
                    down_weights, [lane_row, (step + 1) * DOWN_K_TILE], [(down_n_tile // 2), DOWN_K_TILE],
                    target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                bank = bank0 + 0
                raw_0 = pl.reinterpret_view(raw0, pl.BF16, shape=[(down_n_tile // 2) * 128])
                # The padded pitch is physical. Only the valid rows are copied to L1.
                # The register store and the NZ view must address the same slot.
                storage_0: pl.Tile[
                    [((down_n_tile // 2) + 1) * 128], pl.BF16, pl.MemRef("down_weight_nz", slots=2)[0], pl.Mem.Vec,
                ] = pl.tile.create([((down_n_tile // 2) + 1) * 128], pl.BF16, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    mask_0 = pl.reg.full_mask(lanes=128)
                    for row_0 in pl.hardware_loop((down_n_tile // 2)):
                        values_0 = pl.reg.load(raw_0, row_0 * 128, lanes=128)
                        _packed_0 = pl.reg.store(storage_0, row_0 * 16, values_0, mask_0, block_stride=(down_n_tile // 2) + 1)
                view_0: pl.Tile[
                    [(down_n_tile // 2) + 1, 128], pl.BF16, pl.MemRef("down_weight_nz", slots=2)[0], pl.Mem.Vec,
                    pl.TileView(valid_shape=[(down_n_tile // 2), 128], blayout=pl.TileLayout.col_major,
                                slayout=pl.TileLayout.row_major, fractal=512),
                ] = pl.tile.create([(down_n_tile // 2) + 1, 128], pl.BF16, target_memory=pl.Mem.Vec)
                # Only the L1 write needs a returned credit. The first four banks start free.
                if step >= 4:
                    pl.system.wait_intra_block(pl.cast(bank + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
                row_offset = subblock * (down_n_tile // 2)
                if bank == 0:
                    _sent = pl.tile.assemble(weight0, view_0, [row_offset, 0])
                elif bank == 1:
                    _sent = pl.tile.assemble(weight1, view_0, [row_offset, 0])
                elif bank == 2:
                    _sent = pl.tile.assemble(weight2, view_0, [row_offset, 0])
                else:
                    _sent = pl.tile.assemble(weight3, view_0, [row_offset, 0])
                pl.system.set_intra_block(pl.cast(4 + bank + subblock * 16, pl.INT32), pipe=pl.PipeType.MTE3)
                bank = bank0 + 1
                raw_1 = pl.reinterpret_view(raw1, pl.BF16, shape=[(down_n_tile // 2) * 128])
                # Bind the second panel to slot 1 of the same allocation.
                # Its valid shape excludes the padding row.
                storage_1: pl.Tile[
                    [((down_n_tile // 2) + 1) * 128], pl.BF16, pl.MemRef("down_weight_nz", slots=2)[1], pl.Mem.Vec,
                ] = pl.tile.create([((down_n_tile // 2) + 1) * 128], pl.BF16, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    mask_1 = pl.reg.full_mask(lanes=128)
                    for row_1 in pl.hardware_loop((down_n_tile // 2)):
                        values_1 = pl.reg.load(raw_1, row_1 * 128, lanes=128)
                        _packed_1 = pl.reg.store(storage_1, row_1 * 16, values_1, mask_1, block_stride=(down_n_tile // 2) + 1)
                view_1: pl.Tile[
                    [(down_n_tile // 2) + 1, 128], pl.BF16, pl.MemRef("down_weight_nz", slots=2)[1], pl.Mem.Vec,
                    pl.TileView(valid_shape=[(down_n_tile // 2), 128], blayout=pl.TileLayout.col_major,
                                slayout=pl.TileLayout.row_major, fractal=512),
                ] = pl.tile.create([(down_n_tile // 2) + 1, 128], pl.BF16, target_memory=pl.Mem.Vec)
                # Only the L1 write needs a returned credit. The first four banks start free.
                if step >= 4:
                    pl.system.wait_intra_block(pl.cast(bank + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
                row_offset = subblock * (down_n_tile // 2)
                if bank == 0:
                    _sent = pl.tile.assemble(weight0, view_1, [row_offset, 0])
                elif bank == 1:
                    _sent = pl.tile.assemble(weight1, view_1, [row_offset, 0])
                elif bank == 2:
                    _sent = pl.tile.assemble(weight2, view_1, [row_offset, 0])
                else:
                    _sent = pl.tile.assemble(weight3, view_1, [row_offset, 0])
                pl.system.set_intra_block(pl.cast(4 + bank + subblock * 16, pl.INT32), pipe=pl.PipeType.MTE3)
        weight_event = pl.cast(WEIGHT_RING_RETIRED + 16 * subblock, pl.INT32)
        # Only clusters that staged a Down panel receive a ring release.
        if block < down_tasks:
            pl.system.wait_intra_block(weight_event, pipe=pl.PipeType.MTE3)
    up_full_tasks = query_width // (QKV_CLUSTERS * up_n_tile) * QKV_CLUSTERS
    up_full_width = up_full_tasks * up_n_tile
    up_tail_n = (query_width - up_full_width) // QKV_CLUSTERS
    _stage_up_weight(weight0, weight1, weight2, weight3, weights, block * up_n_tile, 0, subblock, 0, up_n_tile // 2, up_n_tile, False, query_width)
    # Load panel 1 after the activation DMA so Q and KV can overlap its transfer.
    up_bytes = pl.tensor.view(weights, [query_width * Q_LORA], offsets=[UP_OFFSET])
    up_matrix = pl.tensor.view(up_bytes, [query_width, Q_LORA])
    down_event = pl.cast(DOWN_DONE + 16 * subblock, pl.INT32)
    if subblock == 0:
        gamma_offset = UP_OFFSET + query_width * (Q_LORA + Q_LORA // 32)
        if block < rows // band:
            xf_gamma_bytes = pl.tensor.view(weights, [2 * Q_LORA], offsets=[gamma_offset])
            xf_gamma_raw = pl.load(xf_gamma_bytes, [0], [2 * Q_LORA], target_memory=pl.Mem.Vec)
            xf_gamma = pl.tile.reinterpret_view(xf_gamma_raw, pl.BF16)
            xf_row = block * band
            pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
            xf_source = pl.load(down, [xf_row, 0], [band, Q_LORA], target_memory=pl.Mem.Vec)
            _prefetched: pl.Tile[[up_n_tile // 2, FIRST_K], pl.UINT8, pl.MemRef("second_raw"), pl.Mem.Vec] = pl.tile.load(
                up_matrix, [block * up_n_tile, FIRST_K],
                [up_n_tile // 2, FIRST_K], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            xf_inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            xf_words = pl.create_tile([(band + 1) * Q_LORA // 4], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
            flat_source = pl.reshape(xf_source, [band * Q_LORA])
            payload_bytes = pl.reinterpret_view(xf_words, pl.INT8, shape=[Q_LORA // 32, (band + 1) * 32])
            xf_packed = pl.reinterpret_view(payload_bytes, pl.FP8E4M3FN)
            payload_grid = pl.tensor.view(qb_payload, [Q_LORA // 32, rows * 32])
            first_scales = pl.create_tile([((band + 3) // 4 * 16)], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            _q_transform_panel(flat_source, xf_gamma, xf_inverse, xf_words, 0, FIRST_K, first_scales, band)
            panel_payload = pl.tile.slice(
                xf_packed, [FIRST_K // 32, (band + 1) * 32], [0 // 32, 0],
                valid_shape=[FIRST_K // 32, band * 32],
            )
            _payload = pl.store(panel_payload, [0 // 32, xf_row * 32], payload_grid)
            scale_bytes = pl.reinterpret_view(first_scales, pl.UINT8, shape=[1, (band + 3) // 4 * 32])
            xf_codes = pl.reinterpret_view(scale_bytes, pl.FP8E8M0)
            first_codes = pl.set_validshape(xf_codes, 1, band * (FIRST_K // 32))
            _scales = pl.store(first_codes, [0, xf_row * (FIRST_K // 32)], qb_scale)
            pl.system.set_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.MTE3)
            tail_scales = pl.create_tile([band * ((Q_LORA - FIRST_K) // 64)], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            _q_transform_panel(flat_source, xf_gamma, xf_inverse, xf_words, FIRST_K, Q_LORA - FIRST_K, tail_scales, band)
            panel_payload = pl.tile.slice(
                xf_packed, [(Q_LORA - FIRST_K) // 32, (band + 1) * 32], [FIRST_K // 32, 0],
                valid_shape=[(Q_LORA - FIRST_K) // 32, band * 32],
            )
            _payload = pl.store(panel_payload, [FIRST_K // 32, xf_row * 32], payload_grid)
            scale_bytes = pl.reinterpret_view(tail_scales, pl.UINT8, shape=[1, band * ((Q_LORA - FIRST_K) // 32)])
            xf_codes = pl.reinterpret_view(scale_bytes, pl.FP8E8M0)
            _scales = pl.store(xf_codes, [0, FIRST_K * rows // 32 + xf_row * ((Q_LORA - FIRST_K) // 32)], qb_scale)
        else:
            pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
            _prefetched: pl.Tile[[up_n_tile // 2, FIRST_K], pl.UINT8, pl.MemRef("second_raw"), pl.Mem.Vec] = pl.tile.load(
                up_matrix, [block * up_n_tile, FIRST_K],
                [up_n_tile // 2, FIRST_K], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            pl.system.set_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.MTE3)
        pl.system.set_intra_block(QUERY_READY, pipe=pl.PipeType.MTE3)
    else:
        gain = pl.load(kv_norm, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
        logical_rows = pl.tensor.dim(slots, 0)
        slot_count = pl.tensor.dim(cache, 0) * PAGE_ROWS
        cache_flat = pl.tensor.view(cache, [slot_count, CACHE_BYTES])
        if block >= rows // band:
            pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
            _prefetched: pl.Tile[[up_n_tile // 2, FIRST_K], pl.UINT8, pl.MemRef("second_raw"), pl.Mem.Vec] = pl.tile.load(
                up_matrix, [block * up_n_tile + up_n_tile // 2, FIRST_K],
                [up_n_tile // 2, FIRST_K], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
        for xf_chunk in pl.range(block, rows // band, workers):
            xf_row = xf_chunk * band
            xf_rope = pl.tile.create([band + 1, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            for xf_index in pl.range(band):
                xf_slot = slot_count
                if xf_row + xf_index < logical_rows:
                    xf_slot = pl.cast(pl.read(slots, [xf_row + xf_index]), pl.INDEX)
                angle_row = 0
                if xf_slot >= 0 and xf_slot < slot_count:
                    angle_row = pl.cast(pl.read(row_ids, [xf_row + xf_index]), pl.INDEX)
                xf_rope = pl.tile.gather_row(
                    xf_rope, angles, [xf_index, 0], [angle_row, 0], [band + 1, 64], valid_shape=[1, 64],
                )
            if xf_chunk == block:
                pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
            xf_kv = pl.load(down, [xf_row, Q_LORA], [band, HEAD_DIM], target_memory=pl.Mem.Vec)
            if xf_chunk == block:
                _prefetched: pl.Tile[[up_n_tile // 2, FIRST_K], pl.UINT8, pl.MemRef("second_raw"), pl.Mem.Vec] = pl.tile.load(
                    up_matrix, [block * up_n_tile + up_n_tile // 2, FIRST_K],
                    [up_n_tile // 2, FIRST_K], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
            xf_raw = pl.reshape(xf_kv, [band * HEAD_DIM])
            rope_flat = pl.reshape(xf_rope, [(band + 1) * 64])
            xf_output = pl.create_tile([band * 544], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
            _kv_transform(xf_raw, gain, rope_flat, xf_output, band)
            output_rows = pl.reshape(xf_output, [band, 544])
            for xf_index in pl.range(band):
                xf_slot = slot_count
                if xf_row + xf_index < logical_rows:
                    xf_slot = pl.cast(pl.read(slots, [xf_row + xf_index]), pl.INDEX)
                if xf_slot >= 0 and xf_slot < slot_count:
                    xf_entry = pl.tile.slice(output_rows, [1, 544], [xf_index, 0], valid_shape=[1, CACHE_BYTES])
                    _stored = pl.store(xf_entry, [xf_slot, 0], cache_flat)
    second: pl.Tile[[up_n_tile // 2, FIRST_K], pl.UINT8, pl.MemRef("second_raw"), pl.Mem.Vec] = pl.tile.create([up_n_tile // 2, FIRST_K], pl.UINT8, target_memory=pl.Mem.Vec)
    tail_origin = up_full_width + block * up_tail_n + subblock * 64
    tail_even = pl.tile.create([64, FIRST_K], pl.UINT8, target_memory=pl.Mem.Vec)
    tail_odd = pl.tile.create([64, FIRST_K], pl.UINT8, target_memory=pl.Mem.Vec)
    if up_full_tasks == 2 * QKV_CLUSTERS and up_n_tile == 512:
        up_even = pl.tile.load(
            up_matrix, [block * up_n_tile + subblock * (up_n_tile // 2), 2 * FIRST_K],
            [up_n_tile // 2, FIRST_K], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
        )
        up_odd = second
        for step in pl.unroll(1, 2 * Q_PANELS):
            bank = step % 2
            if bank == 1:
                raw = pl.reinterpret_view(up_odd, pl.BF16, shape=[up_n_tile // 2 * 128])
            else:
                raw = pl.reinterpret_view(up_even, pl.BF16, shape=[up_n_tile // 2 * 128])
            nz: pl.Tile[
                [up_n_tile // 2, 128], pl.BF16, pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                            fractal=512, compact=pl.CompactMode.row_plus_one),
            ] = pl.tile.create([up_n_tile // 2, 128], pl.BF16, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=128)
                for row in pl.hardware_loop(up_n_tile // 2):
                    values = pl.reg.load(raw, row * 128, lanes=128)
                    _packed = pl.reg.store(nz, row * 16, values, mask, block_stride=up_n_tile // 2 + 1)
            if step + 2 < 2 * Q_PANELS:
                n = (block + (step + 2) // Q_PANELS * QKV_CLUSTERS) * up_n_tile + subblock * (up_n_tile // 2)
                k = (step + 2) % Q_PANELS * FIRST_K
                if bank == 1:
                    up_odd: pl.Tile[[up_n_tile // 2, FIRST_K], pl.UINT8, pl.MemRef("second_raw"), pl.Mem.Vec] = pl.tile.load(up_matrix, [n, k], [up_n_tile // 2, FIRST_K],
                                         target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                else:
                    up_even = pl.tile.load(up_matrix, [n, k], [up_n_tile // 2, FIRST_K],
                                         target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            elif up_tail_n > 0:
                if bank == 0:
                    tail_even = pl.tile.load(up_matrix, [tail_origin, 0], [64, FIRST_K],
                                             target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                else:
                    tail_odd = pl.tile.load(up_matrix, [tail_origin, FIRST_K], [64, FIRST_K],
                                            target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.wait_intra_block(pl.cast(bank + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
            if bank == 0:
                if subblock == 0:
                    _sent = pl.tile.assemble(weight0, nz, [0, 0])
                else:
                    _sent = pl.tile.assemble(weight1, nz, [0, 0])
            else:
                if subblock == 0:
                    _sent = pl.tile.assemble(weight2, nz, [0, 0])
                else:
                    _sent = pl.tile.assemble(weight3, nz, [0, 0])
            pl.system.set_intra_block(pl.cast(4 + bank + subblock * 16, pl.INT32), pipe=pl.PipeType.MTE3)
    else:
        pl.system.wait_intra_block(pl.cast(1 + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
        _stage_weight(weight0, weight1, weight2, weight3, second, subblock, 1, up_n_tile // 2, up_n_tile, False, False)
        for up_task in pl.range(block, up_full_tasks, workers):
            for step in pl.range(Q_PANELS):
                if up_task != block or step >= 2:
                    bank = (up_task // workers + step) % 2
                    pl.system.wait_intra_block(pl.cast(bank + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
                    _stage_up_weight(
                        weight0, weight1, weight2, weight3, weights,
                        up_task * up_n_tile, step * FIRST_K, subblock, bank, up_n_tile // 2, up_n_tile, False, query_width,
                    )
    if up_tail_n > 0:
        if up_full_tasks != 2 * QKV_CLUSTERS or up_n_tile != 512:
            tail_even = pl.tile.load(up_matrix, [tail_origin, 0], [64, FIRST_K],
                                     target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            tail_odd = pl.tile.load(up_matrix, [tail_origin, FIRST_K], [64, FIRST_K],
                                    target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        for tick in pl.unroll(Q_PANELS):
            tail_bank = (up_full_tasks // QKV_CLUSTERS + tick) % 2
            if tick % 2 == 0:
                tail_raw = pl.reinterpret_view(tail_even, pl.BF16, shape=[64 * 128])
            else:
                tail_raw = pl.reinterpret_view(tail_odd, pl.BF16, shape=[64 * 128])
            tail_nz: pl.Tile[
                [64, 128], pl.BF16, pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                            fractal=512, compact=pl.CompactMode.row_plus_one),
            ] = pl.tile.create([64, 128], pl.BF16, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                tail_mask = pl.reg.full_mask(lanes=128)
                for r in pl.hardware_loop(64):
                    tail_values = pl.reg.load(tail_raw, r * 128, lanes=128)
                    _tail_packed = pl.reg.store(tail_nz, r * 16, tail_values, tail_mask, block_stride=65)
            if tick + 2 < Q_PANELS:
                if tick % 2 == 0:
                    tail_even = pl.tile.load(up_matrix, [tail_origin, (tick + 2) * FIRST_K], [64, FIRST_K],
                                             target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                else:
                    tail_odd = pl.tile.load(up_matrix, [tail_origin, (tick + 2) * FIRST_K], [64, FIRST_K],
                                            target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            pl.system.wait_intra_block(pl.cast(tail_bank + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
            if tail_bank == 0:
                _tail_sent = pl.tile.assemble(weight0, tail_nz, [subblock * 64, 0])
            else:
                _tail_sent = pl.tile.assemble(weight2, tail_nz, [subblock * 64, 0])
            pl.system.set_intra_block(pl.cast(4 + tail_bank + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
    # Consume both outstanding Up weight-free events before the MIX task exits.
    for bank in pl.unroll(UP_BANKS):
        pl.system.wait_intra_block(pl.cast(bank + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
    return cache, qb_payload, qb_scale


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _qkv_group(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor,
    down: pl.InOut[pl.Tensor], qb_payload: pl.InOut[pl.Tensor], qb_scale: pl.InOut[pl.Tensor],
    cache: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, down_n_tile: pl.constexpr, up_n_tile: pl.constexpr,
    query_width: pl.constexpr,
):
    """Bind the explicitly synchronized Cube and Vector kernels to one task."""
    down, query = _qkv_cube(
        payload, scales, weights, qb_payload, qb_scale, down, query,
        rows, down_m_tile, down_n_tile, up_n_tile, query_width,
    )
    cache, qb_payload, qb_scale = _qkv_vector(
        down, weights, kv_norm, angles, row_ids, slots, cache, qb_payload, qb_scale, rows, down_m_tile, down_n_tile, up_n_tile, query_width, (rows + 31) // 32 if rows != 80 else 4,
    )
    return down, qb_payload, qb_scale, cache, query


@pl.jit.inline(auto_scope=False)
def qkv_lora_incore(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor, query: pl.Out[pl.Tensor], cache: pl.InOut[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, down_n_tile: pl.constexpr, up_n_tile: pl.constexpr,
    query_width: pl.constexpr,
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
            down, qb_payload, qb_scale, cache, query, rows, down_m_tile, down_n_tile, up_n_tile, query_width,
        )
    return query, cache
