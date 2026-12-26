# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Shared V4.1 Q/KV projection, normalization, RoPE, and window cache publication."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pypto.language as pl
import pypto.language.distributed as pld
import torch

from prefill_cp_allgather import prefill_cp_gather_rows
from rope_tables import rope_row_ids
from config import CP_SIZE, COMPRESSED_CACHE_BYTES, DECODE_MAX_TOKENS, FLASH as M, T_DYN, WINDOW_CACHE_BYTES
from gemm import (
    MX_M_TILE, MX_K_TILE,
    golden_gemm_bf16_via_mxfp8_to_bf16_sequential, golden_mxfp8_linear_grouped_sum,
)
from input_pack import standalone_window_writers
from kernel_source import materialize_kernel_source
from rmsnorm import EPS, golden_rms_norm


# Dynamic shape variables.
QA_INPUT_ROWS = pl.dynamic("QA_INPUT_ROWS")
QA_SCALE_COLS = pl.dynamic("QA_SCALE_COLS")

# model config
LOCAL_H = M.num_attention_heads
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
Q_NORM_SCALE_PAIRS = Q_LORA // 64

QUERY_WIDTH = LOCAL_H * HEAD_DIM
INDEX_QUERY_WIDTH = M.index_n_heads * M.index_head_dim
QKV_WIDTH = Q_LORA + HEAD_DIM
MX_GROUP = M.weight_block_size[0]

DECODE_ROPE_ROWS_DYN = pl.dynamic("DECODE_ROPE_ROWS_DYN")
NATIVE_CORES = 32
NATIVE_WEIGHT_BYTES = QKV_WIDTH * (D + D // 32) + QUERY_WIDTH * (Q_LORA + Q_LORA // 32) + 2 * Q_LORA
NATIVE_INDEXED_WEIGHT_BYTES = NATIVE_WEIGHT_BYTES + INDEX_QUERY_WIDTH * (Q_LORA + Q_LORA // 32)

KERNELS = Path(__file__).parent / "kernels"


# tiling
Q_B_N_TILE = 256
KV_N_TILE = 64
KV_BALANCED_M_TILE = 96
QKV_SCALE_TILE = MX_M_TILE * MX_K_TILE // 32
PROJ_M_TILE = 80
PROJ_WIDE_M_TILE = 128
_DECODE_Q_ROWS_M80 = (DECODE_MAX_TOKENS + PROJ_M_TILE - 1) // PROJ_M_TILE * PROJ_M_TILE
_DECODE_Q_ROWS_M128 = (DECODE_MAX_TOKENS + PROJ_WIDE_M_TILE - 1) // PROJ_WIDE_M_TILE * PROJ_WIDE_M_TILE
DECODE_Q_M_TILE = PROJ_WIDE_M_TILE if _DECODE_Q_ROWS_M128 <= _DECODE_Q_ROWS_M80 else PROJ_M_TILE
NATIVE_VALIDATION_WORKERS = 32
Q_NORM_FOLD = 1024
Q_NORM_SCALE_GROUP_TILE = ((Q_LORA // 64 + 7) // 8) * 8
WINDOW_HEAD_DIM = 512
MAIN_ROW_TILE = 64
MAIN_BATCH_ROWS = MAIN_ROW_TILE * 16
# A5 measurements place the BF16 store crossover near 256 MiB.
MAIN_CACHEABLE_ROWS = (256 * 1024 * 1024) // (HEAD_DIM * 2)
MAIN_UB_STRIDE = HEAD_DIM // 2 + 128

# Window tiling.
WINDOW_ROW_TILE = 8
WINDOW_FULL_ROW_TILE = 32
# Thirty-two 528-byte rows span whole 512-byte cache lines. Assign every
# write to the same slot to one worker, even when the slot list repeats.
WINDOW_OWNER_ROWS = 32
WINDOW_PAGE_SIZE = 128
WINDOW_SLOT_TILE = 128
WINDOW_LAST_UINT32_PAGE = (1 << 32) - WINDOW_PAGE_SIZE
# A request can span multiple groups. Only the final page of each group may be retained on the tail path.
WINDOW_GROUP_ROWS = 512
WINDOW_GROUP_PAGES = WINDOW_GROUP_ROWS // WINDOW_PAGE_SIZE
WINDOW_SLOT_BUFFER_ROWS = 4096
WINDOW_HALF_PAGE = WINDOW_PAGE_SIZE // 2

# Packed decode QKV layout, tiling, and synchronization.
DOWN_SCALE_OFFSET = QKV_WIDTH * D
UP_OFFSET = DOWN_SCALE_OFFSET + QKV_WIDTH * (D // 32)
DOWN_DONE = 9
WEIGHT_RING_RETIRED = 11
QUERY_READY = 10
QUERY_TILE_READY = 12
QUERY_FIRST_READY = 13
FIRST_K = 256
UP_K_TILE = 128
UP_BANKS = 2
QKV_CLUSTERS = 32
QKV_TILE_ROWS = 256
DOWN_K_TILE = 256
Q_PANELS = Q_LORA // (2 * UP_K_TILE)


@pl.jit.inline(auto_scope=False)
def _load_qkv_work(
    x: pl.Tensor,
    inputs: pl.Tile[[2 * MX_M_TILE, MX_K_TILE], pl.BF16, pl.Mem.Vec],
    work: pl.Scalar[pl.INDEX],
    slot: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
):
    t0 = work // (D // MX_K_TILE) * MX_M_TILE
    k0 = work % (D // MX_K_TILE) * MX_K_TILE
    rows = pl.max(0, pl.min(MX_M_TILE, num_tokens - t0))
    if rows > 0:
        input_row = slot * MX_M_TILE
        inputs = pl.tile.gather_row(inputs, x, [input_row, 0], [t0, k0], [MX_M_TILE, MX_K_TILE], valid_shape=[rows, MX_K_TILE])
    return inputs


@pl.jit.inline(auto_scope=False)
def _q_normalize_rows(
    source: pl.Tile[[MX_M_TILE, Q_LORA], pl.BF16, pl.Mem.Vec, pl.TileView(stride=[Q_LORA, 1])],
    gamma: pl.Tile[[Q_LORA], pl.BF16, pl.Mem.Vec],
    normalized: pl.Tile[[MX_M_TILE * Q_LORA], pl.BF16, pl.Mem.Vec],
    active: pl.Scalar[pl.INDEX],
    full_storage_tile: pl.constexpr,
):
    """Write the RMS-normalized active rows at the BF16 rounding boundary."""
    inverse_rows = pl.tile.create([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    expanded = pl.tile.create([MX_M_TILE * Q_LORA], dtype=pl.FP32, target_memory=pl.Mem.Vec)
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

    with pl.reg_scope():
        apply_full = pl.reg.full_mask(lanes=64)
        reloaded_inverses = pl.reg.load(inverse_rows, 0, lanes=64)
        first_only = pl.reg.active_mask(1, lanes=64)
        for norm_row in pl.hardware_loop(active):
            inverse_index = pl.reg.broadcast(pl.cast(norm_row, pl.UINT32), lanes=64, dtype=pl.UINT32)
            selected_inverse = pl.reg.gather_lanes(reloaded_inverses, inverse_index)
            scalar_inverse = pl.reg.reduce_max(selected_inverse, first_only)
            row_inverse = pl.reg.broadcast(scalar_inverse, lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(Q_LORA // 64):
                norm_column = chunk * 64
                offset = norm_row * Q_LORA + norm_column
                normalized_value = pl.reg.load(expanded, offset, lanes=64)
                gamma_raw = pl.reg.load(gamma, norm_column, lanes=64)
                gain = pl.reg.convert(gamma_raw, dtype=pl.FP32)
                normalized_value = pl.reg.mul(normalized_value, row_inverse, apply_full)
                normalized_value = pl.reg.mul(normalized_value, gain, apply_full)
                rounded = pl.reg.convert(normalized_value, dtype=pl.BF16, rounding="R", saturate=False)
                _latent_written = pl.reg.store(normalized, offset, rounded)



@pl.jit.inline(auto_scope=False)
def _q_norm_quant_rows(
    source: pl.Tile[[MX_M_TILE, Q_LORA], pl.BF16, pl.Mem.Vec, pl.TileView(stride=[Q_LORA, 1])],
    gamma: pl.Tile[[Q_LORA], pl.BF16, pl.Mem.Vec],
    normalized: pl.Tile[[MX_M_TILE * Q_LORA], pl.BF16, pl.Mem.Vec],
    quant_words: pl.Tile[[MX_M_TILE * Q_LORA // 4], pl.UINT32, pl.Mem.Vec],
    row_scales: pl.Tile[[MX_M_TILE * 32], pl.UINT32, pl.Mem.Vec],
    active: pl.Scalar[pl.INDEX],
):
    _q_normalize_rows(source, gamma, normalized, active, False)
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
            for quant_chunk in pl.hardware_loop(Q_LORA // 256):
                quant_column = quant_chunk * 256
                quant_offset = quant_row * Q_LORA + quant_column
                quant_input = pl.reg.load(normalized, quant_offset, lanes=256)
                quant_value = pl.reg.convert(quant_input, dtype=pl.FP32)

                # Quantize eight groups of 32 with independent shared exponents.
                magnitude = pl.reg.abs(quant_value, quant_wide_mask)
                maximum = pl.reg.reduce_max(magnitude, quant_wide_mask, group_size=32)
                maximum_bits = pl.reg.interpret_cast(maximum, dtype=pl.INT32)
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
                payload_offset = quant_row * (Q_LORA // 4) + quant_chunk * 64
                _payload_written = pl.reg.store(quant_words, payload_offset, packed)
            _row_scales_written = pl.reg.store(row_scales, quant_row * 32, row_codes, code_prefix)


@pl.jit.inline(auto_scope=False)
def norm_projection_tile(
    input_flat: pl.Tile[[rows * width], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    gamma: pl.Tile[[width], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    rows: pl.constexpr,
    width: pl.constexpr,
):
    """Normalize a 16 x 1280 Q tile or a 4 x 5120 draft context tile in BF16."""
    fold_chunks = width // 5 // 64
    partial_count = 4 * fold_chunks
    partials = pl.create_tile([rows * (width * 4 // 5 // 64) + 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    inverse_rows = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    rounded = pl.create_tile([rows * width], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask64 = pl.reg.full_mask(lanes=64)
        zeros = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        _pad = pl.reg.store(partials, rows * partial_count, zeros)
        # Fold the final fifth onto the first fifth before reducing the 64-lane partial sums.
        for row_idx in pl.hardware_loop(rows):
            base_offset = row_idx * width
            for fold_chunk in pl.hardware_loop(fold_chunks):
                low = pl.reg.convert(
                    pl.reg.load(input_flat, base_offset + fold_chunk * 64, lanes=64), dtype=pl.FP32
                )
                high = pl.reg.convert(
                    pl.reg.load(input_flat, base_offset + partial_count * 64 + fold_chunk * 64, lanes=64),
                    dtype=pl.FP32,
                )
                squares = pl.reg.add(
                    pl.reg.mul(low, low, mask64), pl.reg.mul(high, high, mask64), mask64
                )
                partial_sum = pl.reg.reduce_sum(squares, mask64, reassoc=True)
                _fold = pl.reg.store(partials, row_idx * partial_count + fold_chunk, partial_sum)
            for body_chunk in pl.hardware_loop(3 * fold_chunks):
                x = pl.reg.convert(
                    pl.reg.load(input_flat, base_offset + (body_chunk + fold_chunks) * 64, lanes=64),
                    dtype=pl.FP32,
                )
                square_sum = pl.reg.reduce_sum(pl.reg.mul(x, x, mask64), mask64, reassoc=True)
                _sum64 = pl.reg.store(partials, row_idx * partial_count + body_chunk + fold_chunks, square_sum)
        pl.reg.mem_bar("VST_VLD")
        partial_mask = pl.reg.active_mask(width * 4 // 5 // 64, lanes=64)
        for row in pl.hardware_loop(rows):
            values = pl.reg.load(partials, row * partial_count, lanes=64)
            total = pl.reg.reduce_sum(values, partial_mask, reassoc=True)
            _sum = pl.reg.store(inverse_rows, row, total)
        pl.reg.mem_bar("VST_VLD")
        inverse_store_mask = pl.reg.full_mask(lanes=64)
        # Read only the initialized row sums.
        active_mask = pl.reg.active_mask(rows, lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        row_sums = pl.reg.gather(inverse_rows, lane, active_mask)
        # Correct the reciprocal square root for all active rows together.
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        half = pl.reg.broadcast(0.5, lanes=64, dtype=pl.FP32)
        three_halves = pl.reg.broadcast(1.5, lanes=64, dtype=pl.FP32)
        variances_scaled = pl.reg.muls(row_sums, 1.0 / width, active_mask)
        adjusted = pl.reg.adds(variances_scaled, EPS, active_mask)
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

        _inverses_written = pl.reg.store(inverse_rows, 0, inverses, inverse_store_mask)

        pl.reg.mem_bar("VST_VLD")
        channel_mask = pl.reg.full_mask(lanes=128)
        # Round once to BF16 so both output paths quantize the same values.
        for channel_chunk in pl.hardware_loop(width // 128):
            weight_part = pl.reg.convert(
                pl.reg.load(gamma, channel_chunk * 128, lanes=128), dtype=pl.FP32
            )
            for row in pl.hardware_loop(rows):
                offset = row * width + channel_chunk * 128
                row_inverse = pl.reg.load(inverse_rows, row, lanes=1)
                inverse = pl.reg.broadcast(row_inverse, lanes=128, dtype=pl.FP32)
                normalize_input = pl.reg.convert(
                    pl.reg.load(input_flat, offset, lanes=128), dtype=pl.FP32
                )
                result = pl.reg.mul(
                    pl.reg.mul(normalize_input, inverse, channel_mask), weight_part, channel_mask
                )
                normalized_bf16 = pl.reg.convert(result, dtype=pl.BF16, rounding="R", saturate=False)
                _rounded = pl.reg.store(rounded, offset, normalized_bf16)
    return rounded


@pl.jit.inline(auto_scope=False)
def quantize_projection_tile(rounded: pl.Tile[[MX_M_TILE * Q_LORA], pl.BF16, pl.Mem.Vec]):
    """Encode 20,480 BF16 elements into MXFP8 payload words and row-major group exponents."""
    code_bytes = pl.create_tile([640], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    group_maxima = pl.create_tile([1280], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    reciprocal_bits = pl.create_tile([640], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    payload_words = pl.create_tile([5120], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        max_mask = pl.reg.full_mask(lanes=256)
        # Absolute BF16 bit patterns preserve exponent ordering, including non-finite inputs.
        signless = pl.reg.broadcast(0x7FFF, lanes=256, dtype=pl.UINT16)
        for window in pl.hardware_loop(80):
            abs_source = pl.reg.interpret_cast(
                pl.reg.load(rounded, window * 256, lanes=256), dtype=pl.UINT16
            )
            maxima = pl.reg.reduce_max(
                pl.reg.bitwise_and(abs_source, signless), max_mask, group_size=32
            )
            _mx = pl.reg.store(group_maxima, window * 16, maxima)
        pl.reg.mem_bar("VST_VLD")
        m128 = pl.reg.full_mask(lanes=128)
        # For exponent E > 8, encode E - 8 and scale by the BF16 power with exponent 262 - E.
        bias = pl.reg.broadcast(262, lanes=128, dtype=pl.UINT16)
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        # Eight group maxima occupy the low eight lanes of each 16-lane result.
        select_index = pl.reg.add(
            lane, pl.reg.bitwise_and(lane, pl.reg.broadcast(0xFFF8, lanes=128, dtype=pl.UINT16)), m128
        )
        for segment_idx in pl.hardware_loop(5):
            group_exp = pl.reg.shift_rights(
                pl.reg.gather(group_maxima, select_index, m128, base_offset=segment_idx * 256),
                7,
                m128,
            )
            needs_scale = pl.reg.compares(group_exp, 8, m128, predicate="gt")
            inverse_bits = pl.reg.shift_lefts(pl.reg.sub(bias, group_exp, needs_scale), 7, m128)
            code = pl.reg.adds(group_exp, 0xFFF8, needs_scale)
            _code = pl.reg.store(
                code_bytes, segment_idx * 128, pl.reg.convert(code, dtype=pl.UINT8, saturate=False)
            )
            _reci = pl.reg.store(reciprocal_bits, segment_idx * 128, inverse_bits)
        pl.reg.mem_bar("VST_VLD")
        mask256 = pl.reg.full_mask(lanes=256)
        for window_idx in pl.hardware_loop(80):
            scale_bits = pl.reg.load(reciprocal_bits, window_idx * 8, lanes=8)
            gain = pl.reg.interpret_cast(pl.reg.group_broadcast(scale_bits, lanes=256), dtype=pl.BF16)
            values = pl.reg.load(rounded, window_idx * 256, lanes=256)
            scaled_values = pl.reg.mul(values, gain, mask256)
            scaled_fp32 = pl.reg.convert(scaled_values, dtype=pl.FP32)
            encoded = pl.reg.convert(scaled_fp32, dtype=pl.FP8E4M3FN, rounding="R", saturate=True)
            _enc = pl.reg.store(
                payload_words, window_idx * 64, pl.reg.interpret_cast(encoded, dtype=pl.UINT32)
            )
    return payload_words, code_bytes


@pl.jit.inline(auto_scope=False)
def pack_projection_scales(
    code_bytes: pl.Tile[[MX_M_TILE * Q_LORA // MX_GROUP], pl.UINT8, pl.Mem.Vec],
    rows: pl.constexpr,
    width: pl.constexpr,
):
    """Pack scale pairs in M16 order. Smaller tiles only publish the first rows of each pair."""
    pairs = pl.reinterpret_view(code_bytes, pl.UINT16, shape=[rows * (width // 64)])
    packed = pl.create_tile([width // 64 * MX_M_TILE], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        row = pl.reg.bitwise_and(lane, pl.reg.broadcast(rows - 1, lanes=128, dtype=pl.UINT16))
        index = pl.reg.add(pl.reg.muls(row, width // 64, full), pl.reg.shift_rights(lane, 4, full), full)
        for segment in pl.hardware_loop((width // 64 + 7) // 8):
            mask = pl.reg.active_mask(pl.min(128, width // 64 * MX_M_TILE - segment * 128), lanes=128)
            values = pl.reg.gather(pairs, index, mask, base_offset=segment * 8)
            _written = pl.reg.store(packed, segment * 128, values, mask)
    packed_bytes = pl.reinterpret_view(packed, pl.UINT8, shape=[width // 64, MX_M_TILE * 2])
    return pl.reinterpret_view(packed_bytes, pl.FP8E8M0)


@pl.jit.inline(auto_scope=False)
def q_norm_full(
    projected: pl.Tensor,
    weight: pl.Tensor,
    latent: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    write_latent: pl.constexpr,
):
    """Normalize full M16 tiles of projected Q rows and publish their M16-packed MXFP8 representation."""
    scale_rows = pl.tensor.dim(scales, 1) // (MX_M_TILE * 2)
    scale_matrix = pl.reshape(scales, [scale_rows, MX_M_TILE * 2])
    tile_count = pl.tensor.dim(payload, 0) // MX_M_TILE
    workers = pl.min(tile_count, pl.system.available_aiv_count())
    # Each AIV handles strided 16-row tiles and loads the shared norm weight once.
    with pl.spmd(workers, name_hint="q_norm_quant_full"):
        worker = pl.tile.get_block_idx()
        worker_count = pl.tile.get_block_num()
        gamma = pl.load(weight, [0], [Q_LORA], target_memory=pl.Mem.Vec)
        for iteration in pl.pipeline(
            0, (tile_count - 1 - worker + worker_count) // worker_count, 1, stage=2
        ):
            tile = worker + iteration * worker_count
            first_row = tile * MX_M_TILE
            input_rows = pl.load(projected, [first_row, 0], [MX_M_TILE, Q_LORA], target_memory=pl.Mem.Vec)
            input_flat = pl.reshape(input_rows, [MX_M_TILE * Q_LORA])
            rounded = norm_projection_tile(input_flat, gamma, MX_M_TILE, Q_LORA)
            if write_latent:
                pl.store(pl.reshape(rounded, [MX_M_TILE, Q_LORA]), [first_row, 0], latent)

            payload_words, code_bytes = quantize_projection_tile(rounded)
            scale_bytes = pack_projection_scales(code_bytes, MX_M_TILE, Q_LORA)
            payload_tile = pl.reinterpret_view(
                pl.reinterpret_view(payload_words, pl.INT8, shape=[MX_M_TILE, Q_LORA]), pl.FP8E4M3FN
            )
            pl.store(payload_tile, [first_row, 0], payload)
            pl.store(scale_bytes, [tile * Q_NORM_SCALE_PAIRS, 0], scale_matrix)
    return latent, payload, scales


@pl.jit.inline(auto_scope=False)
def _q_norm_with_outputs(projected: pl.Tensor, weight: pl.Tensor, latent: pl.Out[pl.Tensor],
                         payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
                         rows: pl.Scalar[pl.INT32], write_latent: pl.constexpr):
    capacity = pl.tensor.dim(payload, 0)
    if Q_LORA == 1280 and EPS == 1e-6 and rows == capacity and rows > 0 and rows % MX_M_TILE == 0:
        q_norm_full(projected, weight, latent, payload, scales, write_latent)
    else:
        _q_norm_quant_rows_dispatch(projected, weight, latent, payload, scales, rows, write_latent)
    return latent, payload, scales


@pl.jit.inline(auto_scope=False)
def q_norm_quant(projected: pl.Tensor, weight: pl.Tensor, latent: pl.Out[pl.Tensor],
                 payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], rows: pl.Scalar[pl.INT32]):
    """Publish the normalized BF16 Q latent and its M16-packed MXFP8 representation."""
    return _q_norm_with_outputs(projected, weight, latent, payload, scales, rows, True)


@pl.jit.inline(auto_scope=False)
def _q_norm_quant_rows_dispatch(
    projected: pl.Tensor,
    weight: pl.Tensor,
    latent: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INT32],
    write_latent: pl.constexpr,
):
    """Normalize latent rows and write M16-packed MXFP8 outputs."""
    capacity = pl.tensor.dim(payload, 0)
    scale_rows = capacity // MX_M_TILE * (Q_LORA // 64)
    scale_blocks = pl.reshape(scales, [scale_rows, MX_M_TILE * 2])
    # Use half-tiles when all packed groups fit across the available Vector cores.
    available_vectors = pl.system.available_aiv_count()
    row_tile = MX_M_TILE
    if capacity <= (MX_M_TILE // 2) * available_vectors:
        row_tile = MX_M_TILE // 2
    chunks = capacity // row_tile
    norm_workers = pl.max(pl.min(chunks, available_vectors), 1)
    with pl.spmd(norm_workers, name_hint="q_norm_quant"):
        worker = pl.tile.get_block_idx()
        workers = pl.tile.get_block_num()
        for first in pl.range(worker * row_tile, capacity, workers * row_tile):
            active = pl.max(0, pl.min(row_tile, rows - first))
            quant_bytes = pl.create_tile([MX_M_TILE * Q_LORA], dtype=pl.INT8, target_memory=pl.Mem.Vec)
            quant_words = pl.reinterpret_view(quant_bytes, pl.UINT32, shape=[MX_M_TILE * Q_LORA // 4])
            scale_pairs = pl.create_tile([Q_NORM_SCALE_GROUP_TILE * MX_M_TILE], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            row_scales = pl.create_tile([MX_M_TILE * 32], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
            row_scale_halves = pl.reinterpret_view(row_scales, pl.UINT16, shape=[MX_M_TILE * 64])
            if active > 0:
                source = pl.load(projected, [first, 0], [MX_M_TILE, Q_LORA], valid_shape=[active, Q_LORA], target_memory=pl.Mem.Vec)
                gamma = pl.load(weight, [0], [Q_LORA], target_memory=pl.Mem.Vec)
                normalized = pl.create_tile([MX_M_TILE * Q_LORA], dtype=pl.BF16, target_memory=pl.Mem.Vec)

                # Constant row counts let PTOAS prove disjoint UB accesses.
                # Pad partial groups in UB before using a fixed trip count.
                if active == MX_M_TILE // 2:
                    _q_norm_quant_rows(source, gamma, normalized, quant_words, row_scales, MX_M_TILE // 2)
                elif active == MX_M_TILE:
                    _q_norm_quant_rows(source, gamma, normalized, quant_words, row_scales, MX_M_TILE)
                else:
                    padded = pl.tile.fillpad(source, pad_value=pl.PadValue.zero)
                    if active < MX_M_TILE // 2:
                        _q_norm_quant_rows(padded, gamma, normalized, quant_words, row_scales, MX_M_TILE // 2)
                    else:
                        _q_norm_quant_rows(padded, gamma, normalized, quant_words, row_scales, MX_M_TILE)
                if write_latent:
                    latent_tile = pl.reshape(normalized, [MX_M_TILE, Q_LORA])
                    valid_latent = pl.tile.slice(latent_tile, [MX_M_TILE, Q_LORA], [0, 0], valid_shape=[active, Q_LORA])
                    pl.store(valid_latent, [first, 0], latent)

            with pl.reg_scope():
                empty_scale_row = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT16)
                for scale_pad in pl.hardware_loop(row_tile - active):
                    scale_row_index = active + scale_pad
                    _row_scale_zeroed = pl.reg.store(row_scale_halves, scale_row_index * 64, empty_scale_row)
                # Gather eight groups at a time into M16 order. An 8-row
                # chunk wraps the upper half to initialized rows in its half-tile.
                transpose_full = pl.reg.full_mask(lanes=128)
                transpose_lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
                row_bits = pl.reg.broadcast(pl.cast(row_tile - 1, pl.UINT16), lanes=128, dtype=pl.UINT16)
                transpose_row = pl.reg.bitwise_and(transpose_lane, row_bits)
                transpose_row_offset = pl.reg.shift_lefts(transpose_row, 6, transpose_full)
                transpose_group = pl.reg.shift_rights(transpose_lane, 4, transpose_full)
                group_offset = pl.reg.shift_lefts(transpose_group, 1, transpose_full)
                transpose_index = pl.reg.add(transpose_row_offset, group_offset, transpose_full)
                for scale_vec in pl.hardware_loop(Q_NORM_SCALE_GROUP_TILE // 8):
                    scale_offset = scale_vec * 16
                    pair_data = pl.reg.gather(row_scale_halves, transpose_index, transpose_full, base_offset=scale_offset)
                    _scales_written = pl.reg.store(scale_pairs, scale_vec * 128, pair_data)

            if active < row_tile:
                with pl.reg_scope():
                    padding = pl.reg.broadcast(0, lanes=256, dtype=pl.INT8)
                    for inactive in pl.hardware_loop(row_tile - active):
                        pad_row = active + inactive
                        for pad_chunk in pl.hardware_loop(Q_LORA // 256):
                            _payload_zeroed = pl.reg.store(quant_bytes, pad_row * Q_LORA + pad_chunk * 256, padding)

            quantized = pl.reinterpret_view(quant_bytes, pl.FP8E4M3FN, shape=[MX_M_TILE, Q_LORA])
            valid_payload = pl.tile.slice(quantized, [MX_M_TILE, Q_LORA], [0, 0], valid_shape=[row_tile, Q_LORA])
            pl.store(valid_payload, [first, 0], payload)
            scale_bytes = pl.reinterpret_view(scale_pairs, pl.UINT8, shape=[Q_NORM_SCALE_GROUP_TILE, MX_M_TILE * 2])
            scale_codes = pl.reinterpret_view(scale_bytes, pl.FP8E8M0)
            valid_scales = pl.tile.slice(scale_codes, [Q_LORA // 64, MX_M_TILE * 2], [0, 0], valid_shape=[Q_LORA // 64, row_tile * 2])
            # An 8-row chunk writes one half of each scale group inside its M16 block.
            scale_row = first // MX_M_TILE * (Q_LORA // 64)
            scale_column = first % MX_M_TILE * 2
            pl.store(valid_scales, [scale_row, scale_column], scale_blocks)
    return latent, payload, scales


@pl.jit.inline(auto_scope=False)
def qkv_quant(
    x: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    row_tile: pl.constexpr = 80,
):
    """Quantize shared Q/KV inputs with padded rows and M16-packed scales."""
    capacity = pl.tensor.dim(x, 0)
    projection_rows = ((capacity + row_tile - 1) // row_tile) * row_tile
    # Shared input covers both native projection row tiles.
    index_rows = ((capacity + PROJ_M_TILE - 1) // PROJ_M_TILE) * PROJ_M_TILE
    padded_rows = pl.max(projection_rows, index_rows)
    payload = pl.create_tensor([padded_rows, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, padded_rows * (D // 32)], dtype=pl.FP8E8M0)
    quant_blocks = (padded_rows // MX_M_TILE) * (D // MX_K_TILE)
    quant_workers = pl.min(quant_blocks, 2 * pl.system.available_cluster_count())
    if num_tokens == 72 and padded_rows == 80:
        quant_workers = pl.min(quant_workers, 50)
    with pl.spmd(quant_workers, name_hint="qkv_quant"):
        first = pl.tile.get_block_idx()
        workers = pl.tile.get_block_num()
        column_tiles = D // MX_K_TILE
        total = padded_rows // MX_M_TILE * column_tiles
        if first < total:
            inputs = pl.create_tile([2 * MX_M_TILE, MX_K_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            output = pl.create_tile([2 * MX_M_TILE * MX_K_TILE], dtype=pl.INT8, target_memory=pl.Mem.Vec)
            # Reserve a full 256-byte register store per scale slot.
            codes = pl.create_tile([QKV_SCALE_TILE], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
            inputs = _load_qkv_work(x, inputs, first, 0, num_tokens)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
            rounds = (total - first + workers - 1) // workers
            for iteration in pl.range(rounds):
                work = first + iteration * workers
                slot = iteration % 2
                next_slot = 1 - slot
                next_work = work + workers
                # Prefetch the next tile while the vector pipe consumes the current slot.
                if next_work < total:
                    if iteration > 0:
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, next_slot)
                    inputs = _load_qkv_work(x, inputs, next_work, next_slot, num_tokens)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, next_slot)
                t0 = work // column_tiles * MX_M_TILE
                k0 = work % column_tiles * MX_K_TILE
                rows = pl.max(0, pl.min(MX_M_TILE, num_tokens - t0))
                source = pl.reshape(inputs, [2 * MX_M_TILE * MX_K_TILE])
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, slot)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, slot)
                output_words = pl.reinterpret_view(output, pl.UINT32, shape=[2 * MX_M_TILE * MX_K_TILE // 4])
                with pl.reg_scope():
                    # Keep aligned row and slot offsets visible to register lowering.
                    slot_row = slot * MX_M_TILE
                    code_offset = slot * (QKV_SCALE_TILE // 2)
                    full = pl.reg.full_mask(lanes=MX_K_TILE)
                    groups = pl.reg.full_mask(lanes=MX_K_TILE // 32)
                    packed_mask = pl.reg.full_mask(lanes=64)
                    # Eight words per group pair hold two rows of scale bytes each.
                    lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    pair_mask = pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32)
                    pair_index = pl.reg.shift_rights(lane, 3, packed_mask)
                    pair_index = pl.reg.bitwise_and(pair_index, pair_mask, packed_mask)
                    low_index = pl.reg.shift_lefts(pair_index, 4, packed_mask)
                    high_index = pl.reg.adds(low_index, 8, packed_mask)
                    row_mask = pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32)
                    row_indices = pl.reg.bitwise_and(lane, row_mask, packed_mask)
                    zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
                    for row, (packed_scales,) in pl.hardware_loop(rows, init_values=(zero,)):
                        tile_row = slot_row + row
                        offset = tile_row * MX_K_TILE
                        raw = pl.reg.load(source, offset, lanes=MX_K_TILE)
                        value = pl.reg.convert(raw, dtype=pl.FP32)
                        magnitude = pl.reg.abs(value, full)
                        maximum = pl.reg.reduce_max(magnitude, full, group_size=32)
                        maximum_bits = pl.reg.interpret_cast(maximum, dtype=pl.INT32)
                        exponent = pl.reg.shift_rights(maximum_bits, 23, groups)
                        exponent = pl.reg.adds(exponent, -8, groups)
                        exponent = pl.reg.maximums(exponent, 0, groups)
                        nonzero = pl.reg.minimums(exponent, 1, groups)
                        reciprocal_code = pl.reg.muls(exponent, -1, groups)
                        reciprocal_code = pl.reg.adds(reciprocal_code, 254, groups)
                        reciprocal_code = pl.reg.mul(reciprocal_code, nonzero, groups)
                        reciprocal_bits = pl.reg.shift_lefts(reciprocal_code, 23, groups)
                        reciprocal = pl.reg.interpret_cast(reciprocal_bits, dtype=pl.FP32)
                        reciprocal = pl.reg.group_broadcast(reciprocal, lanes=MX_K_TILE)
                        value = pl.reg.mul(value, reciprocal, full)
                        value = pl.reg.maximums(value, -448.0, full)
                        value = pl.reg.minimums(value, 448.0, full)
                        fp8 = pl.reg.convert(value, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                        words = pl.reg.interpret_cast(fp8, dtype=pl.UINT32)
                        word_offset = tile_row * (MX_K_TILE // 4)
                        _payload = pl.reg.store(output_words, word_offset, words)

                        scale_words = pl.reg.interpret_cast(exponent, dtype=pl.UINT32)
                        scale_words = pl.reg.group_broadcast(scale_words, lanes=64)
                        low = pl.reg.gather_lanes(scale_words, low_index)
                        high = pl.reg.gather_lanes(scale_words, high_index)
                        high = pl.reg.shift_lefts(high, 8, packed_mask)
                        pair = pl.reg.bitwise_or(low, high, packed_mask)
                        bit = pl.cast((row % 2) * 16, pl.INT16)
                        pair = pl.reg.shift_lefts(pair, bit, packed_mask)
                        word = pl.cast(row // 2, pl.UINT32)
                        row_selected = pl.reg.compares(row_indices, word, packed_mask, predicate="eq")
                        pair = pl.reg.select(row_selected, pair, zero)
                        updated_scales = pl.reg.bitwise_or(packed_scales, pair, packed_mask)
                        packed_scales = pl.yield_(updated_scales)
                    _scales = pl.reg.store(codes, code_offset, packed_scales)
                    padding = pl.reg.broadcast(0, lanes=MX_K_TILE // 4, dtype=pl.UINT32)
                    for inactive in pl.hardware_loop(MX_M_TILE - rows):
                        row = rows + inactive
                        tile_row = slot_row + row
                        word_offset = tile_row * (MX_K_TILE // 4)
                        _payload_pad = pl.reg.store(output_words, word_offset, padding)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, slot)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, slot)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, slot)
                output_rows = pl.reshape(output, [2 * MX_M_TILE, MX_K_TILE])
                output_tile = pl.tile.slice(output_rows, [MX_M_TILE, MX_K_TILE], [slot * MX_M_TILE, 0])
                quantized = pl.reinterpret_view(output_tile, pl.FP8E4M3FN)
                scale_bytes = pl.reinterpret_view(codes, pl.UINT8, shape=[2, 2 * QKV_SCALE_TILE])
                scale_tile = pl.tile.slice(scale_bytes, [1, QKV_SCALE_TILE], [slot, 0])
                scale_codes = pl.reinterpret_view(scale_tile, pl.FP8E8M0)
                scale_offset = t0 * (D // 32) + k0 // MX_K_TILE * QKV_SCALE_TILE
                pl.store(quantized, [t0, k0], payload)
                pl.store(scale_codes, [0, scale_offset], scales)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, slot)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
            if rounds > 1:
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
            pl.system.barrier(pipe=pl.PipeType.ALL)
    return payload, scales, padded_rows


@pl.jit.inline(auto_scope=False)
def qa_proj(
    payload: pl.Tensor,
    weight: pl.Tensor,
    activation_scale: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
    max_workers: pl.constexpr,
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
):
    """Project tiles with two L1 panels of five MX fragments each."""
    panel_k = 5 * k_tile
    panel_pairs = D // (2 * panel_k)
    # Each scale band packs 16 tokens and one exponent per 32 K values.
    scale_width = 16 * (k_tile // 32)
    panel_scale_width = 5 * scale_width
    output_tiles = Q_LORA // n_tile
    nz_weight: pl.Tensor[[5120, 1280], pl.FP8E4M3FN, pl.NZ] = weight[:, :]
    raw_b = pl.tensor.view(weight_scale, [80, 2560], layout=pl.ND)
    tasks = ((tokens + m_tile - 1) // m_tile) * output_tiles
    budget = pl.min(max_workers, pl.system.available_cluster_count())
    workers = pl.max(1, pl.min(tasks, budget))
    for worker in pl.spmd(workers, sync_start=False, name_hint="proj_q_a"):
        scale_bands = pl.tensor.dim(activation_scale, 1) // 2560
        raw_a = pl.tensor.view(activation_scale, [scale_bands, 2560], layout=pl.ND)
        for base in pl.range(0, tasks, pl.tile.get_block_num()):
            task = base + worker
            if task < tasks:
                row = task // output_tiles * m_tile
                col = task % output_tiles * n_tile
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                # Fill both L1 banks before starting the first five-fragment panel.
                a_pre0: pl.Tile[[m_tile, 5 * k_tile], pl.FP8E4M3FN, pl.MemRef("mat_a0"), pl.Mem.Mat] = pl.load(payload, [row, 0], [m_tile, 5 * k_tile], target_memory=pl.Mem.Mat)
                b_pre0: pl.Tile[[5 * k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("mat_b0"), pl.Mem.Mat] = pl.load(nz_weight, [0, col], [5 * k_tile, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                a0_0_pre_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a0_0"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                a0_0_pre_dst = pl.tile.reshape(a0_0_pre_buf, [m_tile // 16, k_tile // 2])
                a0_0_pre_loaded = pl.tile.gather_row(a0_0_pre_dst, raw_a, [0, 0], [row // 16, 0], [m_tile // 16, k_tile // 2])
                b0_0_pre_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b0_0"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b0_0_pre_dst = pl.tile.reshape(b0_0_pre_buf, [n_tile // 16, k_tile // 2])
                b0_0_pre_loaded = pl.tile.gather_row(b0_0_pre_dst, raw_b, [0, 0], [col // 16, 0], [n_tile // 16, k_tile // 2])
                a0_1_pre_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a0_1"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                a0_1_pre_dst = pl.tile.reshape(a0_1_pre_buf, [m_tile // 16, k_tile // 2])
                a0_1_pre_loaded = pl.tile.gather_row(a0_1_pre_dst, raw_a, [0, 0], [row // 16, scale_width], [m_tile // 16, k_tile // 2])
                b0_1_pre_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b0_1"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b0_1_pre_dst = pl.tile.reshape(b0_1_pre_buf, [n_tile // 16, k_tile // 2])
                b0_1_pre_loaded = pl.tile.gather_row(b0_1_pre_dst, raw_b, [0, 0], [col // 16, scale_width], [n_tile // 16, k_tile // 2])
                a0_2_pre_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a0_2"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                a0_2_pre_dst = pl.tile.reshape(a0_2_pre_buf, [m_tile // 16, k_tile // 2])
                a0_2_pre_loaded = pl.tile.gather_row(a0_2_pre_dst, raw_a, [0, 0], [row // 16, 2 * scale_width], [m_tile // 16, k_tile // 2])
                b0_2_pre_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b0_2"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b0_2_pre_dst = pl.tile.reshape(b0_2_pre_buf, [n_tile // 16, k_tile // 2])
                b0_2_pre_loaded = pl.tile.gather_row(b0_2_pre_dst, raw_b, [0, 0], [col // 16, 2 * scale_width], [n_tile // 16, k_tile // 2])
                a0_3_pre_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a0_3"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                a0_3_pre_dst = pl.tile.reshape(a0_3_pre_buf, [m_tile // 16, k_tile // 2])
                a0_3_pre_loaded = pl.tile.gather_row(a0_3_pre_dst, raw_a, [0, 0], [row // 16, 3 * scale_width], [m_tile // 16, k_tile // 2])
                b0_3_pre_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b0_3"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b0_3_pre_dst = pl.tile.reshape(b0_3_pre_buf, [n_tile // 16, k_tile // 2])
                b0_3_pre_loaded = pl.tile.gather_row(b0_3_pre_dst, raw_b, [0, 0], [col // 16, 3 * scale_width], [n_tile // 16, k_tile // 2])
                a0_4_pre_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a0_4"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                a0_4_pre_dst = pl.tile.reshape(a0_4_pre_buf, [m_tile // 16, k_tile // 2])
                a0_4_pre_loaded = pl.tile.gather_row(a0_4_pre_dst, raw_a, [0, 0], [row // 16, 4 * scale_width], [m_tile // 16, k_tile // 2])
                b0_4_pre_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b0_4"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b0_4_pre_dst = pl.tile.reshape(b0_4_pre_buf, [n_tile // 16, k_tile // 2])
                b0_4_pre_loaded = pl.tile.gather_row(b0_4_pre_dst, raw_b, [0, 0], [col // 16, 4 * scale_width], [n_tile // 16, k_tile // 2])
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
                a_pre1: pl.Tile[[m_tile, 5 * k_tile], pl.FP8E4M3FN, pl.MemRef("mat_a1"), pl.Mem.Mat] = pl.load(payload, [row, panel_k], [m_tile, 5 * k_tile], target_memory=pl.Mem.Mat)
                b_pre1: pl.Tile[[5 * k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("mat_b1"), pl.Mem.Mat] = pl.load(nz_weight, [panel_k, col], [5 * k_tile, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                a1_0_pre_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a1_0"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                a1_0_pre_dst = pl.tile.reshape(a1_0_pre_buf, [m_tile // 16, k_tile // 2])
                a1_0_pre_loaded = pl.tile.gather_row(a1_0_pre_dst, raw_a, [0, 0], [row // 16, panel_scale_width], [m_tile // 16, k_tile // 2])
                b1_0_pre_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b1_0"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b1_0_pre_dst = pl.tile.reshape(b1_0_pre_buf, [n_tile // 16, k_tile // 2])
                b1_0_pre_loaded = pl.tile.gather_row(b1_0_pre_dst, raw_b, [0, 0], [col // 16, panel_scale_width], [n_tile // 16, k_tile // 2])
                a1_1_pre_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a1_1"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                a1_1_pre_dst = pl.tile.reshape(a1_1_pre_buf, [m_tile // 16, k_tile // 2])
                a1_1_pre_loaded = pl.tile.gather_row(a1_1_pre_dst, raw_a, [0, 0], [row // 16, 6 * scale_width], [m_tile // 16, k_tile // 2])
                b1_1_pre_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b1_1"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b1_1_pre_dst = pl.tile.reshape(b1_1_pre_buf, [n_tile // 16, k_tile // 2])
                b1_1_pre_loaded = pl.tile.gather_row(b1_1_pre_dst, raw_b, [0, 0], [col // 16, 6 * scale_width], [n_tile // 16, k_tile // 2])
                a1_2_pre_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a1_2"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                a1_2_pre_dst = pl.tile.reshape(a1_2_pre_buf, [m_tile // 16, k_tile // 2])
                a1_2_pre_loaded = pl.tile.gather_row(a1_2_pre_dst, raw_a, [0, 0], [row // 16, 7 * scale_width], [m_tile // 16, k_tile // 2])
                b1_2_pre_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b1_2"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b1_2_pre_dst = pl.tile.reshape(b1_2_pre_buf, [n_tile // 16, k_tile // 2])
                b1_2_pre_loaded = pl.tile.gather_row(b1_2_pre_dst, raw_b, [0, 0], [col // 16, 7 * scale_width], [n_tile // 16, k_tile // 2])
                a1_3_pre_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a1_3"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                a1_3_pre_dst = pl.tile.reshape(a1_3_pre_buf, [m_tile // 16, k_tile // 2])
                a1_3_pre_loaded = pl.tile.gather_row(a1_3_pre_dst, raw_a, [0, 0], [row // 16, 8 * scale_width], [m_tile // 16, k_tile // 2])
                b1_3_pre_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b1_3"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b1_3_pre_dst = pl.tile.reshape(b1_3_pre_buf, [n_tile // 16, k_tile // 2])
                b1_3_pre_loaded = pl.tile.gather_row(b1_3_pre_dst, raw_b, [0, 0], [col // 16, 8 * scale_width], [n_tile // 16, k_tile // 2])
                a1_4_pre_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a1_4"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                a1_4_pre_dst = pl.tile.reshape(a1_4_pre_buf, [m_tile // 16, k_tile // 2])
                a1_4_pre_loaded = pl.tile.gather_row(a1_4_pre_dst, raw_a, [0, 0], [row // 16, 9 * scale_width], [m_tile // 16, k_tile // 2])
                b1_4_pre_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b1_4"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b1_4_pre_dst = pl.tile.reshape(b1_4_pre_buf, [n_tile // 16, k_tile // 2])
                b1_4_pre_loaded = pl.tile.gather_row(b1_4_pre_dst, raw_b, [0, 0], [col // 16, 9 * scale_width], [n_tile // 16, k_tile // 2])
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
                acc = pl.tile.create([m_tile, n_tile], pl.FP32, target_memory=pl.Mem.Acc)
                # Consume alternating panels and refill each bank after its final MTE1 read.
                for cycle in pl.range(panel_pairs):
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
                    mat_a0: pl.Tile[[m_tile, 5 * k_tile], pl.FP8E4M3FN, pl.MemRef("mat_a0"), pl.Mem.Mat] = pl.tile.create([m_tile, 5 * k_tile], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    mat_b0: pl.Tile[[5 * k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("mat_b0"), pl.Mem.Mat] = pl.tile.create([5 * k_tile, n_tile], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    a_reg0: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("a_l0_0"), pl.Mem.Left] = pl.tile.extract(mat_a0, 0, 0, [m_tile, k_tile], target_memory=pl.Mem.Left)
                    a_box0: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("mx_a0_0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([m_tile, k_tile // 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    a_scale0 = pl.tile.move(a_box0, target_memory=pl.Mem.LeftScale)
                    b_reg0: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("b_l0_0"), pl.Mem.Right] = pl.tile.extract(mat_b0, 0, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    b_box0: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("mx_b0_0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([k_tile // 32, n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    b_scale0 = pl.tile.move(b_box0, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    if cycle == 0:
                        acc = pl.matmul_mx(a_reg0, a_scale0, b_reg0, b_scale0)
                    else:
                        acc = pl.matmul_mx_acc(acc, a_reg0, a_scale0, b_reg0, b_scale0)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    a_reg1: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("a_l0_1"), pl.Mem.Left] = pl.tile.extract(mat_a0, 0, k_tile, [m_tile, k_tile], target_memory=pl.Mem.Left)
                    a_box1: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("mx_a0_1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([m_tile, k_tile // 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    a_scale1 = pl.tile.move(a_box1, target_memory=pl.Mem.LeftScale)
                    b_reg1: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("b_l0_1"), pl.Mem.Right] = pl.tile.extract(mat_b0, k_tile, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    b_box1: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("mx_b0_1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([k_tile // 32, n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    b_scale1 = pl.tile.move(b_box1, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    acc = pl.matmul_mx_acc(acc, a_reg1, a_scale1, b_reg1, b_scale1)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    a_reg2: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("a_l0_0"), pl.Mem.Left] = pl.tile.extract(mat_a0, 0, 2 * k_tile, [m_tile, k_tile], target_memory=pl.Mem.Left)
                    a_box2: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("mx_a0_2"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([m_tile, k_tile // 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    a_scale2 = pl.tile.move(a_box2, target_memory=pl.Mem.LeftScale)
                    b_reg2: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("b_l0_0"), pl.Mem.Right] = pl.tile.extract(mat_b0, 2 * k_tile, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    b_box2: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("mx_b0_2"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([k_tile // 32, n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    b_scale2 = pl.tile.move(b_box2, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    acc = pl.matmul_mx_acc(acc, a_reg2, a_scale2, b_reg2, b_scale2)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    a_reg3: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("a_l0_1"), pl.Mem.Left] = pl.tile.extract(mat_a0, 0, 3 * k_tile, [m_tile, k_tile], target_memory=pl.Mem.Left)
                    a_box3: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("mx_a0_3"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([m_tile, k_tile // 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    a_scale3 = pl.tile.move(a_box3, target_memory=pl.Mem.LeftScale)
                    b_reg3: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("b_l0_1"), pl.Mem.Right] = pl.tile.extract(mat_b0, 3 * k_tile, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    b_box3: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("mx_b0_3"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([k_tile // 32, n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    b_scale3 = pl.tile.move(b_box3, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    acc = pl.matmul_mx_acc(acc, a_reg3, a_scale3, b_reg3, b_scale3)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    a_reg4: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("a_l0_0"), pl.Mem.Left] = pl.tile.extract(mat_a0, 0, 4 * k_tile, [m_tile, k_tile], target_memory=pl.Mem.Left)
                    a_box4: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("mx_a0_4"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([m_tile, k_tile // 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    a_scale4 = pl.tile.move(a_box4, target_memory=pl.Mem.LeftScale)
                    b_reg4: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("b_l0_0"), pl.Mem.Right] = pl.tile.extract(mat_b0, 4 * k_tile, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    b_box4: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("mx_b0_4"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([k_tile // 32, n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    b_scale4 = pl.tile.move(b_box4, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    acc = pl.matmul_mx_acc(acc, a_reg4, a_scale4, b_reg4, b_scale4)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    if cycle + 1 < panel_pairs:
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
                        a_next0: pl.Tile[[m_tile, 5 * k_tile], pl.FP8E4M3FN, pl.MemRef("mat_a0"), pl.Mem.Mat] = pl.load(payload, [row, (cycle * 2 + 2) * panel_k], [m_tile, 5 * k_tile], target_memory=pl.Mem.Mat)
                        b_next0: pl.Tile[[5 * k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("mat_b0"), pl.Mem.Mat] = pl.load(nz_weight, [(cycle * 2 + 2) * panel_k, col], [5 * k_tile, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        a0_0_next_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a0_0"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        a0_0_next_dst = pl.tile.reshape(a0_0_next_buf, [m_tile // 16, k_tile // 2])
                        a0_0_next_loaded = pl.tile.gather_row(a0_0_next_dst, raw_a, [0, 0], [row // 16, (cycle * 2 + 2) * panel_scale_width], [m_tile // 16, k_tile // 2])
                        b0_0_next_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b0_0"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b0_0_next_dst = pl.tile.reshape(b0_0_next_buf, [n_tile // 16, k_tile // 2])
                        b0_0_next_loaded = pl.tile.gather_row(b0_0_next_dst, raw_b, [0, 0], [col // 16, (cycle * 2 + 2) * panel_scale_width], [n_tile // 16, k_tile // 2])
                        a0_1_next_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a0_1"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        a0_1_next_dst = pl.tile.reshape(a0_1_next_buf, [m_tile // 16, k_tile // 2])
                        a0_1_next_loaded = pl.tile.gather_row(a0_1_next_dst, raw_a, [0, 0], [row // 16, (cycle * 2 + 2) * panel_scale_width + scale_width], [m_tile // 16, k_tile // 2])
                        b0_1_next_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b0_1"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b0_1_next_dst = pl.tile.reshape(b0_1_next_buf, [n_tile // 16, k_tile // 2])
                        b0_1_next_loaded = pl.tile.gather_row(b0_1_next_dst, raw_b, [0, 0], [col // 16, (cycle * 2 + 2) * panel_scale_width + scale_width], [n_tile // 16, k_tile // 2])
                        a0_2_next_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a0_2"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        a0_2_next_dst = pl.tile.reshape(a0_2_next_buf, [m_tile // 16, k_tile // 2])
                        a0_2_next_loaded = pl.tile.gather_row(a0_2_next_dst, raw_a, [0, 0], [row // 16, (cycle * 2 + 2) * panel_scale_width + 2 * scale_width], [m_tile // 16, k_tile // 2])
                        b0_2_next_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b0_2"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b0_2_next_dst = pl.tile.reshape(b0_2_next_buf, [n_tile // 16, k_tile // 2])
                        b0_2_next_loaded = pl.tile.gather_row(b0_2_next_dst, raw_b, [0, 0], [col // 16, (cycle * 2 + 2) * panel_scale_width + 2 * scale_width], [n_tile // 16, k_tile // 2])
                        a0_3_next_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a0_3"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        a0_3_next_dst = pl.tile.reshape(a0_3_next_buf, [m_tile // 16, k_tile // 2])
                        a0_3_next_loaded = pl.tile.gather_row(a0_3_next_dst, raw_a, [0, 0], [row // 16, (cycle * 2 + 2) * panel_scale_width + 3 * scale_width], [m_tile // 16, k_tile // 2])
                        b0_3_next_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b0_3"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b0_3_next_dst = pl.tile.reshape(b0_3_next_buf, [n_tile // 16, k_tile // 2])
                        b0_3_next_loaded = pl.tile.gather_row(b0_3_next_dst, raw_b, [0, 0], [col // 16, (cycle * 2 + 2) * panel_scale_width + 3 * scale_width], [n_tile // 16, k_tile // 2])
                        a0_4_next_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a0_4"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        a0_4_next_dst = pl.tile.reshape(a0_4_next_buf, [m_tile // 16, k_tile // 2])
                        a0_4_next_loaded = pl.tile.gather_row(a0_4_next_dst, raw_a, [0, 0], [row // 16, (cycle * 2 + 2) * panel_scale_width + 4 * scale_width], [m_tile // 16, k_tile // 2])
                        b0_4_next_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b0_4"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b0_4_next_dst = pl.tile.reshape(b0_4_next_buf, [n_tile // 16, k_tile // 2])
                        b0_4_next_loaded = pl.tile.gather_row(b0_4_next_dst, raw_b, [0, 0], [col // 16, (cycle * 2 + 2) * panel_scale_width + 4 * scale_width], [n_tile // 16, k_tile // 2])
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
                    mat_a1: pl.Tile[[m_tile, 5 * k_tile], pl.FP8E4M3FN, pl.MemRef("mat_a1"), pl.Mem.Mat] = pl.tile.create([m_tile, 5 * k_tile], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    mat_b1: pl.Tile[[5 * k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("mat_b1"), pl.Mem.Mat] = pl.tile.create([5 * k_tile, n_tile], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    a_reg5: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("a_l0_1"), pl.Mem.Left] = pl.tile.extract(mat_a1, 0, 0, [m_tile, k_tile], target_memory=pl.Mem.Left)
                    a_box5: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("mx_a1_0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([m_tile, k_tile // 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    a_scale5 = pl.tile.move(a_box5, target_memory=pl.Mem.LeftScale)
                    b_reg5: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("b_l0_1"), pl.Mem.Right] = pl.tile.extract(mat_b1, 0, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    b_box5: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("mx_b1_0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([k_tile // 32, n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    b_scale5 = pl.tile.move(b_box5, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    acc = pl.matmul_mx_acc(acc, a_reg5, a_scale5, b_reg5, b_scale5)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    a_reg6: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("a_l0_0"), pl.Mem.Left] = pl.tile.extract(mat_a1, 0, k_tile, [m_tile, k_tile], target_memory=pl.Mem.Left)
                    a_box6: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("mx_a1_1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([m_tile, k_tile // 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    a_scale6 = pl.tile.move(a_box6, target_memory=pl.Mem.LeftScale)
                    b_reg6: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("b_l0_0"), pl.Mem.Right] = pl.tile.extract(mat_b1, k_tile, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    b_box6: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("mx_b1_1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([k_tile // 32, n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    b_scale6 = pl.tile.move(b_box6, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    acc = pl.matmul_mx_acc(acc, a_reg6, a_scale6, b_reg6, b_scale6)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    a_reg7: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("a_l0_1"), pl.Mem.Left] = pl.tile.extract(mat_a1, 0, 2 * k_tile, [m_tile, k_tile], target_memory=pl.Mem.Left)
                    a_box7: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("mx_a1_2"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([m_tile, k_tile // 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    a_scale7 = pl.tile.move(a_box7, target_memory=pl.Mem.LeftScale)
                    b_reg7: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("b_l0_1"), pl.Mem.Right] = pl.tile.extract(mat_b1, 2 * k_tile, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    b_box7: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("mx_b1_2"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([k_tile // 32, n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    b_scale7 = pl.tile.move(b_box7, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    acc = pl.matmul_mx_acc(acc, a_reg7, a_scale7, b_reg7, b_scale7)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    a_reg8: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("a_l0_0"), pl.Mem.Left] = pl.tile.extract(mat_a1, 0, 3 * k_tile, [m_tile, k_tile], target_memory=pl.Mem.Left)
                    a_box8: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("mx_a1_3"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([m_tile, k_tile // 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    a_scale8 = pl.tile.move(a_box8, target_memory=pl.Mem.LeftScale)
                    b_reg8: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("b_l0_0"), pl.Mem.Right] = pl.tile.extract(mat_b1, 3 * k_tile, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    b_box8: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("mx_b1_3"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([k_tile // 32, n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    b_scale8 = pl.tile.move(b_box8, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    acc = pl.matmul_mx_acc(acc, a_reg8, a_scale8, b_reg8, b_scale8)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    a_reg9: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("a_l0_1"), pl.Mem.Left] = pl.tile.extract(mat_a1, 0, 4 * k_tile, [m_tile, k_tile], target_memory=pl.Mem.Left)
                    a_box9: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("mx_a1_4"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([m_tile, k_tile // 32], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    a_scale9 = pl.tile.move(a_box9, target_memory=pl.Mem.LeftScale)
                    b_reg9: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("b_l0_1"), pl.Mem.Right] = pl.tile.extract(mat_b1, 4 * k_tile, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    b_box9: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("mx_b1_4"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([k_tile // 32, n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                    b_scale9 = pl.tile.move(b_box9, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    acc = pl.matmul_mx_acc(acc, a_reg9, a_scale9, b_reg9, b_scale9)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    if cycle + 1 < panel_pairs:
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
                        a_next1: pl.Tile[[m_tile, 5 * k_tile], pl.FP8E4M3FN, pl.MemRef("mat_a1"), pl.Mem.Mat] = pl.load(payload, [row, (cycle * 2 + 3) * panel_k], [m_tile, 5 * k_tile], target_memory=pl.Mem.Mat)
                        b_next1: pl.Tile[[5 * k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("mat_b1"), pl.Mem.Mat] = pl.load(nz_weight, [(cycle * 2 + 3) * panel_k, col], [5 * k_tile, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        a1_0_next_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a1_0"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        a1_0_next_dst = pl.tile.reshape(a1_0_next_buf, [m_tile // 16, k_tile // 2])
                        a1_0_next_loaded = pl.tile.gather_row(a1_0_next_dst, raw_a, [0, 0], [row // 16, (cycle * 2 + 3) * panel_scale_width], [m_tile // 16, k_tile // 2])
                        b1_0_next_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b1_0"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b1_0_next_dst = pl.tile.reshape(b1_0_next_buf, [n_tile // 16, k_tile // 2])
                        b1_0_next_loaded = pl.tile.gather_row(b1_0_next_dst, raw_b, [0, 0], [col // 16, (cycle * 2 + 3) * panel_scale_width], [n_tile // 16, k_tile // 2])
                        a1_1_next_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a1_1"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        a1_1_next_dst = pl.tile.reshape(a1_1_next_buf, [m_tile // 16, k_tile // 2])
                        a1_1_next_loaded = pl.tile.gather_row(a1_1_next_dst, raw_a, [0, 0], [row // 16, (cycle * 2 + 3) * panel_scale_width + scale_width], [m_tile // 16, k_tile // 2])
                        b1_1_next_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b1_1"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b1_1_next_dst = pl.tile.reshape(b1_1_next_buf, [n_tile // 16, k_tile // 2])
                        b1_1_next_loaded = pl.tile.gather_row(b1_1_next_dst, raw_b, [0, 0], [col // 16, (cycle * 2 + 3) * panel_scale_width + scale_width], [n_tile // 16, k_tile // 2])
                        a1_2_next_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a1_2"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        a1_2_next_dst = pl.tile.reshape(a1_2_next_buf, [m_tile // 16, k_tile // 2])
                        a1_2_next_loaded = pl.tile.gather_row(a1_2_next_dst, raw_a, [0, 0], [row // 16, (cycle * 2 + 3) * panel_scale_width + 2 * scale_width], [m_tile // 16, k_tile // 2])
                        b1_2_next_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b1_2"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b1_2_next_dst = pl.tile.reshape(b1_2_next_buf, [n_tile // 16, k_tile // 2])
                        b1_2_next_loaded = pl.tile.gather_row(b1_2_next_dst, raw_b, [0, 0], [col // 16, (cycle * 2 + 3) * panel_scale_width + 2 * scale_width], [n_tile // 16, k_tile // 2])
                        a1_3_next_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a1_3"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        a1_3_next_dst = pl.tile.reshape(a1_3_next_buf, [m_tile // 16, k_tile // 2])
                        a1_3_next_loaded = pl.tile.gather_row(a1_3_next_dst, raw_a, [0, 0], [row // 16, (cycle * 2 + 3) * panel_scale_width + 3 * scale_width], [m_tile // 16, k_tile // 2])
                        b1_3_next_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b1_3"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b1_3_next_dst = pl.tile.reshape(b1_3_next_buf, [n_tile // 16, k_tile // 2])
                        b1_3_next_loaded = pl.tile.gather_row(b1_3_next_dst, raw_b, [0, 0], [col // 16, (cycle * 2 + 3) * panel_scale_width + 3 * scale_width], [n_tile // 16, k_tile // 2])
                        a1_4_next_buf: pl.Tile[[m_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_a1_4"), pl.Mem.Mat] = pl.tile.create([m_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        a1_4_next_dst = pl.tile.reshape(a1_4_next_buf, [m_tile // 16, k_tile // 2])
                        a1_4_next_loaded = pl.tile.gather_row(a1_4_next_dst, raw_a, [0, 0], [row // 16, (cycle * 2 + 3) * panel_scale_width + 4 * scale_width], [m_tile // 16, k_tile // 2])
                        b1_4_next_buf: pl.Tile[[n_tile // 16, k_tile // 2], pl.FP8E8M0, pl.MemRef("mx_b1_4"), pl.Mem.Mat] = pl.tile.create([n_tile // 16, k_tile // 2], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b1_4_next_dst = pl.tile.reshape(b1_4_next_buf, [n_tile // 16, k_tile // 2])
                        b1_4_next_loaded = pl.tile.gather_row(b1_4_next_dst, raw_b, [0, 0], [col // 16, (cycle * 2 + 3) * panel_scale_width + 4 * scale_width], [n_tile // 16, k_tile // 2])
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
                # Drain both L0 banks before publishing the valid BF16 tokens.
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
                valid = pl.set_validshape(acc, pl.min(m_tile, tokens - row), n_tile)
                output = pl.store(valid, [row, col], output)
                pl.system.barrier(pipe=pl.PipeType.ALL)
    return output


@pl.jit.inline(auto_scope=False)
def prepare_qb_input(
    payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor,
    tokens: pl.Scalar[pl.INT32], qa_m_tile: pl.constexpr, qa_n_tile: pl.constexpr,
    qa_k_tile: pl.constexpr, qa_max_workers: pl.constexpr, qb_m_tile: pl.constexpr,
):
    """Project Q-A and allocate the packed activation and scale buffers for Q-B."""
    qa_rows = (tokens + qa_m_tile - 1) // qa_m_tile * qa_m_tile
    qb_rows = (tokens + qb_m_tile - 1) // qb_m_tile * qb_m_tile
    payload_rows = pl.max(pl.tensor.dim(payload, 0), pl.max(qa_rows, qb_rows))
    projected = pl.create_tensor([payload_rows, Q_LORA], dtype=pl.BF16)
    projected = qa_proj(payload, wq_a, scales, wq_a_scale, projected, tokens,
                        qa_max_workers, qa_m_tile, qa_n_tile, qa_k_tile)
    qb_payload = pl.create_tensor([payload_rows, Q_LORA], dtype=pl.FP8E4M3FN)
    qb_scales = pl.create_tensor([1, payload_rows * (Q_LORA // 32)], dtype=pl.FP8E8M0)
    return projected, qb_payload, qb_scales


@pl.jit.inline(auto_scope=False)
def q_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    query_latent: pl.Tensor,
    query: pl.Tensor,
    tokens: pl.Scalar[pl.INT32],
    qa_m_tile: pl.constexpr,
    qa_n_tile: pl.constexpr,
    qa_k_tile: pl.constexpr,
    qa_max_workers: pl.constexpr,
    qb_m_tile: pl.constexpr,
    qb_n_tile: pl.constexpr,
    qb_k_tile: pl.constexpr,
    qb_max_workers: pl.constexpr,
):
    """Project the latent and unrotated BF16 query heads."""
    projected, qb_payload, qb_scales = prepare_qb_input(
        payload, scales, wq_a, wq_a_scale, tokens,
        qa_m_tile, qa_n_tile, qa_k_tile, qa_max_workers, qb_m_tile,
    )
    q_norm_quant(projected, q_norm_weight, query_latent, qb_payload, qb_scales, tokens)
    qb_proj(
        qb_payload, wq_b, qb_scales, wq_b_scale, query, tokens, LOCAL_H * HEAD_DIM, 0,
        qb_m_tile, qb_n_tile, qb_k_tile, qb_max_workers, pl.system.task_invalid(),
    )
    return qb_payload, qb_scales


PREFILL_QKV_M_TILE = 256
PREFILL_QB_SHORT_M_TILE = 144


MHC_ROWS_DYN = pl.dynamic("QA_WINDOW_MHC_ROWS_DYN")
MHC_PITCH_DYN = pl.dynamic("QA_WINDOW_MHC_PITCH_DYN")


def prefill_projection_source(name):
    return materialize_kernel_source(f'#include "{name}"\n', KERNELS / name, KERNELS / "prefill_qb.hpp")


@pl.jit.extern(core_type="aic", source=prefill_projection_source("prefill_qa_kv_proj.cpp"), include_dirs=(KERNELS,))
def _qa_kv_proj(
    payload: pl.Tensor[[MHC_ROWS_DYN, D], pl.FP8E4M3FN],
    scales: pl.Tensor[[D // 64, MHC_PITCH_DYN], pl.INT16],
    qa: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN], qa_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    kv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN], kv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    projected: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32],
    mhc_scale_pitch: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def qa_kv_proj(
    payload: pl.Tensor[[MHC_ROWS_DYN, D], pl.FP8E4M3FN],
    scales: pl.Tensor[[D // 64, MHC_PITCH_DYN], pl.INT16],
    qa: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN], qa_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    kv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN], kv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    projected: pl.Tensor, active: pl.Scalar[pl.INT32], worker_limit: pl.Scalar[pl.INDEX],
):
    # The native kernel chooses both tile dimensions from the active prefix.
    workers = pl.min(worker_limit, pl.system.available_cluster_count())
    scale_pitch = pl.cast(pl.tensor.dim(scales, 1), pl.INT32)
    with pl.spmd(workers, name_hint="qa_kv_proj"):
        _qa_kv_proj(payload, scales, qa, qa_scale, kv, kv_scale, projected, active, scale_pitch)
    return projected


@pl.jit.inline(auto_scope=False)
def prefill_q_norm(projected: pl.Tensor, weight: pl.Tensor, start: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INT32],
                   write_latent: pl.constexpr):
    """Normalize a Q-B chunk and pack its MX scales contiguously. Index-Q can also read its BF16 latent."""
    rows = (active + 255) // 256 * 256
    source = pl.slice(projected, [rows, QKV_WIDTH], [start, 0])
    latent = pl.create_tensor([rows, Q_LORA], dtype=pl.BF16)
    payload = pl.create_tensor([rows, Q_LORA], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, rows * (Q_LORA // MX_GROUP)], dtype=pl.FP8E8M0)
    _q_norm_with_outputs(source, weight, latent, payload, scales, active, write_latent)
    return latent, payload, scales


@pl.jit.inline(auto_scope=False)
def prefill_cp_window_kv(
    projected: pl.Tensor, active: pl.Scalar[pl.INT32], capacity: pl.Scalar[pl.INDEX],
    wkv_norm: pl.Tensor, local_rope_cos: pl.Tensor, local_rope_sin: pl.Tensor, kv_write_slots: pl.Tensor,
    kv_active: pl.Scalar[pl.INT32], history_slots: pl.Tensor, window_cache: pl.Tensor, kv_work: pl.Tensor,
    cp_window: pld.DistributedTensor, cp_arrived: pld.DistributedTensor, restore: pl.Tensor,
    group_base: pl.Scalar[pl.INT32], cp_rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    rope_positions: pl.Tensor,
):
    """Normalize and rotate local KV, restore global token order, and publish the window cache."""
    history_rows = pl.tensor.dim(history_slots, 0)
    # The restore map uses the local shard capacity, excluding projection tile padding.
    local_kv = pl.create_tensor([capacity, HEAD_DIM], dtype=pl.BF16)
    _current = kv_norm_rope(
        projected, wkv_norm, local_rope_cos, local_rope_sin,
        local_kv, local_kv, 0, active, Q_LORA, pl.cast(pl.system.available_aiv_count(), pl.INDEX), False,
        rope_positions=rope_positions,
    )
    if active < capacity:
        workers = pl.max(1, pl.min(capacity - active, pl.system.available_aiv_count()))
        with pl.spmd(workers, name_hint="prefill_cp_window_padding"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(active + worker, capacity, workers):
                local_kv[row:row + 1, :] = pl.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
    gathered_rows = capacity * CP_SIZE
    rank_storage = pl.create_tensor([gathered_rows, HEAD_DIM], dtype=pl.BF16)
    rank_kv, gathered = prefill_cp_gather_rows(
        local_kv, cp_window, cp_arrived, rank_storage, group_base, cp_rank, gathered_rows, epoch, CP_SIZE, HEAD_DIM,
    )
    # Restore both the attention workspace and a layer-local source for delayed cache writes.
    rows = pl.cast(kv_active, pl.INDEX)
    restored_kv = pl.create_tensor([pl.max(1, rows), HEAD_DIM], dtype=pl.BF16)
    restore_workers = pl.max(1, pl.min(rows, pl.min(32, pl.system.available_aiv_count())))
    with pl.spmd(restore_workers, name_hint="cp_restore_window_kv", deps=[gathered]) as restored:
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, rows, restore_workers):
            source = pl.cast(pl.read(restore, [row]), pl.INDEX)
            if source >= 0:
                value = pl.load(rank_kv, [source, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
            else:
                value = pl.tile.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
            pl.store(value, [history_rows + row, 0], kv_work)
            pl.store(value, [row, 0], restored_kv)
    if kv_active > 0:
        history_loaded = load_kv_cache_page(window_cache, history_slots, kv_work, 0, history_rows, False)
        cache_rows = pl.tensor.dim(window_cache, 0) * pl.tensor.dim(window_cache, 1)
        flat = pl.reshape(window_cache, [cache_rows, WINDOW_CACHE_BYTES])
        cache_bytes = pl.reshape(window_cache, [1, cache_rows * WINDOW_CACHE_BYTES])
        workers = pl.max(1, pl.min((kv_active + WINDOW_ROW_TILE - 1) // WINDOW_ROW_TILE, pl.system.available_aiv_count()))
        with pl.spmd(workers, name_hint="store_swa_kv_cache", deps=[history_loaded, restored]):
            _published, _bytes = store_swa_kv_cache(restored_kv, kv_write_slots, flat, cache_bytes, kv_active)
    return restored


@pl.jit.inline(auto_scope=False)
def _window_transform(
    raw: pl.Tile[[tile_rows * WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    weight: pl.Tile[[WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[tile_rows * 32], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    sine: pl.Tile[[tile_rows * 32], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    rows: pl.Scalar[pl.INDEX],
    tile_rows: pl.constexpr,
):
    rounded_rows = pl.tile.create([tile_rows * WINDOW_HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    inverse_tiles = pl.tile.create([tile_rows * 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    expanded = pl.tile.create([tile_rows * WINDOW_HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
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

    return rounded_rows


@pl.jit.inline(auto_scope=False)
def _window_postprocess(
    raw: pl.Tile[[WINDOW_ROW_TILE * WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[WINDOW_ROW_TILE * 32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[WINDOW_ROW_TILE * 32], pl.FP32, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
):
    rounded_rows = _window_transform(raw, weight, cosine, sine, rows, WINDOW_ROW_TILE)
    return _encode_window(rounded_rows, rows)


@pl.jit.inline(auto_scope=False)
def _encode_window(rounded_rows: pl.Tile[[WINDOW_ROW_TILE * WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
                   rows: pl.Scalar[pl.INDEX]):
    packed = pl.tile.create([WINDOW_ROW_TILE * WINDOW_HEAD_DIM], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    factors = pl.tile.create([WINDOW_ROW_TILE * 32], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        encode_mask = pl.reg.full_mask(lanes=64)
        group_mask = pl.reg.full_mask(lanes=2)
        for encode_row in pl.hardware_loop(rows):
            for encode_segment in pl.hardware_loop(WINDOW_HEAD_DIM // 64):
                encode_offset = encode_row * WINDOW_HEAD_DIM + encode_segment * 64
                rounded_value = pl.reg.load(rounded_rows, encode_offset, lanes=64)
                encode_value = pl.reg.convert(rounded_value, dtype=pl.FP32)
                magnitude = pl.reg.abs(encode_value, encode_mask)
                # Compute one scale per 32 values before broadcasting it to the payload lanes.
                group_max = pl.reg.reduce_max(magnitude, encode_mask, group_size=32)
                group_scale = pl.reg.muls(pl.reg.maximums(group_max, 1.0e-4, group_mask), 1.0 / 448.0, group_mask)
                scale_exponent_bits = pl.reg.interpret_cast(group_scale, dtype=pl.UINT32)
                rounded_bits = pl.reg.adds(scale_exponent_bits, 8388607, group_mask)
                exponent = pl.reg.shift_rights(rounded_bits, 23, group_mask)
                power_bits = pl.reg.shift_lefts(exponent, 23, group_mask)
                group_scale = pl.reg.interpret_cast(power_bits, dtype=pl.FP32)
                scale = pl.reg.group_broadcast(group_scale, lanes=64)
                quantized = pl.reg.div(encode_value, scale, encode_mask)
                fp8 = pl.reg.convert(quantized, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                bytes8 = pl.reg.interpret_cast(fp8, dtype=pl.UINT8)
                _packed = pl.reg.store(packed, encode_offset, bytes8)
                # Store each pair of UE8M0 codes in the first 16 bytes of the padded row.
                codes = pl.reg.convert(exponent, dtype=pl.UINT8, saturate=False)
                _factors = pl.reg.store(factors, encode_row * 32 + encode_segment * 2, codes)
    return packed, factors


@pl.jit.inline(auto_scope=False)
def _flush_window(
    inputs: pl.Tile[[WINDOW_ROW_TILE, WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    targets: pl.Tile[[WINDOW_ROW_TILE], pl.INT64, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
    cache: pl.Tensor,
):
    # Expose the populated prefix as valid columns for FP8 encoding.
    raw = pl.reshape(inputs, [1, WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    raw = pl.tile.slice(raw, [1, WINDOW_ROW_TILE * WINDOW_HEAD_DIM], [0, 0], valid_shape=[1, rows * WINDOW_HEAD_DIM])
    raw = pl.reshape(raw, [WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    payload, factors = _encode_window(raw, rows)
    payload_rows = pl.reshape(payload, [WINDOW_ROW_TILE, WINDOW_HEAD_DIM])
    # The last 16 bytes of each UB line are padding, never part of the GM record.
    code_rows = pl.reshape(factors, [WINDOW_ROW_TILE, 32])
    for (row,) in pl.while_(init_values=(pl.cast(0, pl.INDEX),)):
        pl.cond(row < rows)
        slot = pl.tile.read(targets, [row])
        count = 1
        scanning = True
        while row + count < rows and scanning:
            next_slot = pl.tile.read(targets, [row + count])
            if next_slot == slot + count:
                count = count + 1
            else:
                scanning = False
        value = pl.tile.slice(payload_rows, [WINDOW_ROW_TILE, WINDOW_HEAD_DIM], [row, 0], valid_shape=[count, WINDOW_HEAD_DIM])
        _payload = pl.store(value, [slot, 0], cache)
        for i in pl.range(count):
            tail = pl.tile.slice(code_rows, [1, 32], [row + i, 0], valid_shape=[1, 16])
            _scales = pl.store(tail, [slot + i, WINDOW_HEAD_DIM], cache)
        next_row = row + count
        final_row = pl.yield_(next_row)
    return cache


@pl.jit.inline(auto_scope=False)
def _window_slot_owner(slot: pl.Scalar[pl.INT64], workers: pl.Scalar[pl.UINT64]):
    # Space a page's stripes across the workers and rotate equal offsets by page.
    unsigned_slot = pl.cast(slot, pl.UINT64)
    page = unsigned_slot // WINDOW_PAGE_SIZE
    stripe = (unsigned_slot % WINDOW_PAGE_SIZE) // WINDOW_OWNER_ROWS
    stripes_per_page = WINDOW_PAGE_SIZE // WINDOW_OWNER_ROWS
    return (page + stripe * workers // stripes_per_page) % workers


@pl.jit.inline(auto_scope=False)
def _contiguous_window_page(
    slot_tile: pl.Tile[[WINDOW_SLOT_TILE], pl.INT64, pl.Mem.Vec],
    first: pl.Scalar[pl.INT64],
):
    # Check both halves of every int64 slot. The caller has already verified
    # that first is page aligned and all expected slots fit in uint32.
    words = pl.reinterpret_view(slot_tile, pl.UINT32, shape=[WINDOW_SLOT_TILE * 2])
    result = pl.tile.create([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        odd = pl.reg.bitwise_and(lanes, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), full)
        low_word = pl.reg.compares(odd, 0, full, predicate="eq")
        offsets = pl.reg.shift_rights(lanes, 1, full)
        zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        diff = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        for chunk in pl.hardware_loop(WINDOW_SLOT_TILE // 32):
            origin = pl.reg.broadcast(pl.cast(first + chunk * 32, pl.UINT32), lanes=64, dtype=pl.UINT32)
            expected = pl.reg.select(low_word, pl.reg.add(origin, offsets, full), zero)
            observed = pl.reg.load(words, chunk * 64, lanes=64)
            diff = pl.reg.bitwise_or(diff, pl.reg.bitwise_xor(observed, expected, full), full)
        unequal = pl.reg.compares(diff, 0, full, predicate="ne")
        errors = pl.reg.select(unequal, pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32),
                               pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32))
        maximum = pl.reg.broadcast(pl.reg.reduce_max(errors, full), lanes=64, dtype=pl.FP32)
        _check = pl.reg.store(result, 0, maximum, full)
    return pl.tile.read(result, [0]) == 0.0


@pl.jit.inline(auto_scope=False)
def _aligned_window_chunk(slot_tile: pl.Tile[[WINDOW_SLOT_BUFFER_ROWS], pl.INT64, pl.Mem.Vec], pages: pl.Scalar[pl.INDEX],
                          tail_only: pl.constexpr):
    # Check both words of every slot. A skipped page must consist entirely of -1.
    words = pl.reinterpret_view(slot_tile, pl.UINT32, shape=[WINDOW_SLOT_BUFFER_ROWS * 2])
    result = pl.tile.create([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        one = pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32)
        missing = pl.reg.broadcast(0xffffffff, lanes=64, dtype=pl.UINT32)
        page_mask = pl.reg.broadcast(WINDOW_LAST_UINT32_PAGE, lanes=64, dtype=pl.UINT32)
        lo = pl.reg.compares(pl.reg.bitwise_and(lanes, one, full), 0, full, predicate="eq")
        offsets = pl.reg.shift_rights(lanes, 1, full)
        diff = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        for page in pl.hardware_loop(pages):
            first_words = pl.reg.load(words, page * WINDOW_PAGE_SIZE * 2, lanes=64)
            first_low = pl.reg.gather_lanes(first_words, zero)
            if tail_only:
                # A group may be entirely skipped when one request spans several groups.
                pos = pl.reg.broadcast(pl.cast(page % WINDOW_GROUP_PAGES, pl.UINT32), lanes=64, dtype=pl.UINT32)
                tail = pl.reg.compares(pos, WINDOW_GROUP_PAGES - 1, full, predicate="eq")
                marker = pl.reg.select(tail, first_low, missing)
                skipped = pl.reg.compare(marker, missing, full, predicate="eq")
            first = pl.reg.bitwise_and(first_low, page_mask, full)
            starts = pl.reg.add(first, offsets, full)
            for chunk in pl.hardware_loop(WINDOW_PAGE_SIZE // 32):
                expected = pl.reg.select(lo, pl.reg.adds(starts, pl.cast(chunk * 32, pl.UINT32), full), zero)
                if tail_only:
                    expected = pl.reg.select(skipped, missing, expected)
                observed = pl.reg.load(words, page * WINDOW_PAGE_SIZE * 2 + chunk * 64, lanes=64)
                diff = pl.reg.bitwise_or(diff, pl.reg.bitwise_xor(observed, expected, full), full)
        unequal = pl.reg.compares(diff, 0, full, predicate="ne")
        errors = pl.reg.select(unequal, pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32),
                               pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32))
        maximum = pl.reg.broadcast(pl.reg.reduce_max(errors, full), lanes=64, dtype=pl.FP32)
        _check = pl.reg.store(result, 0, maximum, full)
    return pl.tile.read(result, [0]) == 0.0


@pl.jit.inline(auto_scope=False)
def _publish_window_run(
    source: pl.Tensor, cache: pl.InOut[pl.Tensor],
    token: pl.Scalar[pl.INDEX], slot: pl.Scalar[pl.INT64], tile_rows: pl.constexpr,
):
    raw = pl.load(source, [token, 0], [tile_rows, WINDOW_HEAD_DIM], target_memory=pl.Mem.Vec)
    values = pl.reshape(raw, [tile_rows * WINDOW_HEAD_DIM])

    # A 528-byte record begins on a 16-byte boundary. Word scatters pack
    # adjacent records without padding before their single contiguous DMA.
    # Single-row scatters need 16 bytes of UB padding, never written to the next slot.
    words = pl.tile.create([(tile_rows * WINDOW_CACHE_BYTES + 31) // 32 * 8], dtype=pl.UINT32,
                           target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        wide = pl.reg.full_mask(lanes=256)
        groups = pl.reg.full_mask(lanes=8)
        full = pl.reg.full_mask(lanes=64)
        two = pl.reg.active_mask(2, lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        pair = pl.reg.bitwise_and(lane, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), full)
        group0 = pl.reg.shift_lefts(pair, 5, full)
        for row in pl.hardware_loop(tile_rows):
            for half in pl.hardware_loop(2):
                value = pl.reg.convert(pl.reg.load(values, row * WINDOW_HEAD_DIM + half * 256, lanes=256), dtype=pl.FP32)
                maximum = pl.reg.reduce_max(pl.reg.abs(value, wide), wide, group_size=32)
                scaled = pl.reg.muls(pl.reg.maximums(maximum, 1.0e-4, groups), 1.0 / 448.0, groups)
                bits = pl.reg.interpret_cast(scaled, dtype=pl.INT32)
                exponent = pl.reg.shift_rights(pl.reg.adds(bits, 8388607, groups), 23, groups)
                scale = pl.reg.interpret_cast(pl.reg.shift_lefts(exponent, 23, groups), dtype=pl.FP32)
                quantized = pl.reg.div(value, pl.reg.group_broadcast(scale, lanes=256), wide)
                payload = pl.reg.convert(quantized, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                word_offsets = pl.reg.adds(lane, pl.cast(row * (WINDOW_CACHE_BYTES // 4) + half * 64, pl.UINT32), full)
                _payload = pl.reg.scatter(words, word_offsets, pl.reg.interpret_cast(payload, dtype=pl.UINT32), full)
                codes = pl.reg.group_broadcast(pl.reg.interpret_cast(exponent, dtype=pl.UINT32), lanes=64)
                codes = pl.reg.bitwise_and(codes, pl.reg.broadcast(255, lanes=64, dtype=pl.UINT32), full)
                packed = pl.reg.gather_lanes(codes, group0)
                code1 = pl.reg.gather_lanes(codes, pl.reg.adds(group0, 8, full))
                packed = pl.reg.bitwise_or(packed, pl.reg.shift_lefts(code1, 8, full), full)
                code2 = pl.reg.gather_lanes(codes, pl.reg.adds(group0, 16, full))
                packed = pl.reg.bitwise_or(packed, pl.reg.shift_lefts(code2, 16, full), full)
                code3 = pl.reg.gather_lanes(codes, pl.reg.adds(group0, 24, full))
                packed = pl.reg.bitwise_or(packed, pl.reg.shift_lefts(code3, 24, full), full)
                scale_offsets = pl.reg.adds(lane, pl.cast(row * (WINDOW_CACHE_BYTES // 4) + WINDOW_HEAD_DIM // 4 + half * 2, pl.UINT32), full)
                _scales = pl.reg.scatter(words, scale_offsets, packed, two)
    data = pl.reinterpret_view(words, pl.UINT8, shape=[1, (tile_rows * WINDOW_CACHE_BYTES + 31) // 32 * 32])
    valid = pl.set_validshape(data, 1, tile_rows * WINDOW_CACHE_BYTES)
    pl.store(valid, [0, slot * WINDOW_CACHE_BYTES], cache)
    return cache


@pl.jit.incore
def store_swa_kv_cache_resolved(
    source: pl.Tensor, writers: pl.Tensor, cache_bytes: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    """Publish disjoint final writers without rescanning other workers' slots."""
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    tiles = (num_tokens + WINDOW_ROW_TILE - 1) // WINDOW_ROW_TILE
    # Rotate consecutive waves so the retained tails of aligned 4K requests
    # do not repeatedly land on the same workers.
    for wave in pl.range((tiles + workers - 1) // workers):
        tile = wave * workers + (worker + wave) % workers
        if tile < tiles:
            start = tile * WINDOW_ROW_TILE
            count = pl.min(WINDOW_ROW_TILE, num_tokens - start)
            slots = pl.load(writers, [start], [WINDOW_ROW_TILE], valid_shape=[count], target_memory=pl.Mem.Vec)
            first = pl.tile.read(slots, [0])
            contiguous = count == WINDOW_ROW_TILE and first >= 0
            live = first >= 0
            for lane in pl.range(1, count):
                slot = pl.tile.read(slots, [lane])
                live = live or slot >= 0
                contiguous = contiguous and slot == first + lane
            if contiguous:
                _run = _publish_window_run(source, cache_bytes, start, pl.cast(first, pl.INT64), WINDOW_ROW_TILE)
            elif live:
                for lane in pl.range(count):
                    slot = pl.tile.read(slots, [lane])
                    if slot >= 0:
                        _row = _publish_window_run(source, cache_bytes, start + lane, pl.cast(slot, pl.INT64), 1)
    return cache_bytes


@pl.jit.incore
def store_swa_kv_cache(
    source: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor],
    cache_bytes: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
) -> tuple[pl.Tensor, pl.Tensor]:
    """Quantize and write the transformed SWA rows owned by this worker."""
    worker = pl.cast(pl.tile.get_block_idx(), pl.UINT64)
    workers = pl.cast(pl.tile.get_block_num(), pl.UINT64)
    inputs = pl.tile.create([WINDOW_ROW_TILE, WINDOW_HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    targets = pl.tile.create([WINDOW_ROW_TILE], dtype=pl.INT64, target_memory=pl.Mem.Vec)
    pending = 0
    regular = False
    if num_tokens > 0 and num_tokens <= WINDOW_SLOT_BUFFER_ROWS and num_tokens % WINDOW_PAGE_SIZE == 0:
        pages = num_tokens // WINDOW_PAGE_SIZE
        groups = num_tokens // WINDOW_GROUP_ROWS
        table = pl.load(slots, [0], [WINDOW_SLOT_BUFFER_ROWS], valid_shape=[num_tokens], target_memory=pl.Mem.Vec)
        first_slot = pl.tile.read(table, [0])
        if first_slot < 0 and num_tokens % WINDOW_GROUP_ROWS == 0:
            regular = _aligned_window_chunk(table, pages, True)
            if regular:
                for tile in pl.range(worker, groups * WINDOW_PAGE_SIZE // WINDOW_FULL_ROW_TILE, workers):
                    group = tile // (WINDOW_PAGE_SIZE // WINDOW_FULL_ROW_TILE)
                    page_token = group * WINDOW_GROUP_ROWS + WINDOW_GROUP_ROWS - WINDOW_PAGE_SIZE
                    page_slot = pl.tile.read(table, [page_token])
                    last_page = True
                    for later in pl.range(group + 1, groups):
                        later_token = (later + 1) * WINDOW_GROUP_ROWS - WINDOW_PAGE_SIZE
                        if page_slot == pl.tile.read(table, [later_token]):
                            last_page = False
                    if page_slot >= 0 and last_page:
                        offset = tile % (WINDOW_PAGE_SIZE // WINDOW_FULL_ROW_TILE) * WINDOW_FULL_ROW_TILE
                        _written = _publish_window_run(
                            source, cache_bytes, page_token + offset, page_slot + offset, WINDOW_FULL_ROW_TILE,
                        )
        else:
            regular = _aligned_window_chunk(table, pages, False)
        if first_slot >= 0 and regular:
            fast_worker = pl.tile.get_block_idx()
            fast_workers = pl.tile.get_block_num()
            for fast_token in pl.range(fast_worker * WINDOW_HALF_PAGE, num_tokens, fast_workers * WINDOW_HALF_PAGE):
                fast_page = fast_token // WINDOW_PAGE_SIZE
                fast_first = pl.tile.read(table, [fast_page * WINDOW_PAGE_SIZE])
                # Equal aligned page IDs overwrite all 128 rows; the final occurrence wins.
                last = True
                for later in pl.range(fast_page + 1, pages):
                    other = pl.tile.read(table, [later * WINDOW_PAGE_SIZE])
                    if fast_first == other:
                        last = False
                if last:
                    fast_slot = fast_first + fast_token % WINDOW_PAGE_SIZE
                    for fast_tile in pl.range(WINDOW_HALF_PAGE // WINDOW_FULL_ROW_TILE):
                        fast_offset = fast_tile * WINDOW_FULL_ROW_TILE
                        _written = _publish_window_run(
                            source, cache_bytes, fast_token + fast_offset, fast_slot + fast_offset, WINDOW_FULL_ROW_TILE,
                        )
    slow_rows = num_tokens
    if regular:
        slow_rows = pl.cast(0, pl.INT32)
    for base in pl.range(0, slow_rows, WINDOW_SLOT_TILE):
        count = pl.min(WINDOW_SLOT_TILE, num_tokens - base)
        slot_tile = pl.load(slots, [base], [WINDOW_SLOT_TILE], valid_shape=[count], target_memory=pl.Mem.Vec)
        regular_page = False
        first = pl.tile.read(slot_tile, [0])
        if count == WINDOW_SLOT_TILE and pending == 0 and workers >= WINDOW_PAGE_SIZE // WINDOW_OWNER_ROWS:
            if first >= 0 and first <= WINDOW_LAST_UINT32_PAGE and first % WINDOW_PAGE_SIZE == 0:
                regular_page = _contiguous_window_page(slot_tile, first)
        if regular_page:
            # Invert the owner function for a full, aligned, verified physical page.
            # Use the same ownership even when this page is repeated later.
            page = pl.cast(first, pl.UINT64) // WINDOW_PAGE_SIZE
            stripes = WINDOW_PAGE_SIZE // WINDOW_OWNER_ROWS
            target_owner = (worker + workers - page % workers) % workers
            stripe = (target_owner * stripes + workers - 1) // workers
            if stripe < stripes and stripe * workers // stripes == target_owner:
                for tile in pl.range(WINDOW_OWNER_ROWS // WINDOW_ROW_TILE):
                    offset = pl.cast(stripe, pl.INDEX) * WINDOW_OWNER_ROWS + tile * WINDOW_ROW_TILE
                    _written = _publish_window_run(
                        source, cache_bytes, base + offset, first + offset, WINDOW_ROW_TILE,
                    )
        else:
            lane = 0
            while lane < count:
                slot = pl.tile.read(slot_tile, [lane])
                accepted = False
                if slot >= 0:
                    accepted = _window_slot_owner(slot, workers) == worker
                if accepted:
                    run = 0
                    scanning = True
                    while lane + run < count and pending + run < WINDOW_ROW_TILE and scanning:
                        target = pl.tile.read(slot_tile, [lane + run])
                        owned = False
                        if target >= 0:
                            owned = _window_slot_owner(target, workers) == worker
                        if owned:
                            _target = pl.tile.write(targets, [pending + run], target)
                            run = run + 1
                        else:
                            scanning = False
                    token = base + lane
                    inputs = pl.tile.gather_row(
                        inputs, source, [pending, 0], [token, 0],
                        [WINDOW_ROW_TILE, WINDOW_HEAD_DIM], valid_shape=[run, WINDOW_HEAD_DIM],
                    )
                    lane = lane + run
                    pending = pending + run
                    if pending == WINDOW_ROW_TILE:
                        cache = _flush_window(inputs, targets, WINDOW_ROW_TILE, cache)
                        pending = 0
                else:
                    lane = lane + 1
    if pending > 0:
        cache = _flush_window(inputs, targets, pending, cache)
    return cache, cache_bytes


@pl.jit.inline(auto_scope=False)
def _materialize_main(cache: pl.Tensor, slot: pl.Scalar[pl.INDEX], kv: pl.Tensor,
                      dest: pl.Scalar[pl.INDEX], capacity: pl.constexpr, rows: pl.Scalar[pl.INDEX],
                      stream: pl.Scalar[pl.BOOL]):
    # Pad the last scale register in UB only. GM records remain tightly packed.
    raw = pl.tile.create([capacity, MAIN_UB_STRIDE], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    raw = pl.tile.gather_row(raw, cache, [0, 0], [slot, 0], [capacity, MAIN_UB_STRIDE],
                             valid_shape=[rows, COMPRESSED_CACHE_BYTES])
    flat = pl.tile.reshape(raw, [capacity * MAIN_UB_STRIDE])
    fp8 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(flat, pl.INT8), pl.FP8E4M3FN)
    packed = pl.tile.reinterpret_view(raw, pl.FP4E2M1X2)
    out = pl.tile.create([capacity * HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=128)
        lanes = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        groups = pl.reg.shift_rights(lanes, 4, mask)
        for row in pl.hardware_loop(rows):
            sf = pl.reg.load(fp8, row * MAIN_UB_STRIDE + 256, lanes=128)
            sf32 = pl.reg.convert(sf, dtype=pl.FP32)
            sf16 = pl.reg.convert(sf32, dtype=pl.BF16, rounding="R", saturate=False)
            codes = pl.reg.interpret_cast(sf16, dtype=pl.UINT16)
            for frag in pl.unroll(4):
                data = pl.reg.load(packed, row * MAIN_UB_STRIDE + frag * 64, lanes=64)
                v = pl.reg.convert(data, dtype=pl.BF16)
                g = pl.reg.adds(groups, pl.cast(frag * 8, pl.UINT16), mask)
                scales = pl.reg.interpret_cast(pl.reg.gather_lanes(codes, g), dtype=pl.BF16)
                _stored = pl.reg.store(out, row * HEAD_DIM + frag * 128, pl.reg.mul(v, scales, mask), mask)
    panel = pl.tile.reshape(out, [capacity, HEAD_DIM])
    valid = pl.set_validshape(panel, rows, HEAD_DIM)
    if stream:
        pl.store(valid, [dest, 0], kv, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
    else:
        pl.store(valid, [dest, 0], kv)


# DeepInfer v4_modules/attn.py: stage history before publishing overlapping window slots.
@pl.jit.inline(auto_scope=False)
def _materialize_window_row(
    cache: pl.Tensor, slot: pl.Scalar[pl.INDEX], kv: pl.Tensor, dest: pl.Scalar[pl.INDEX],
):
    # Pad only the tile, never the GM record.
    raw = pl.tile.create([1, 544], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    raw = pl.tile.gather_row(raw, cache, [0, 0], [slot, 0], [1, 544], valid_shape=[1, WINDOW_CACHE_BYTES])
    flat = pl.tile.reshape(raw, [544])
    fp8 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(flat, pl.INT8), pl.FP8E4M3FN)
    out = pl.tile.create([512], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=128)
        lanes = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        raw_sf = pl.reg.load(flat, 416, lanes=128)
        codes = pl.reg.shift_lefts(pl.reg.convert(raw_sf, dtype=pl.UINT16), 7, mask)
        groups = pl.reg.shift_rights(lanes, 5, mask)
        for frag in pl.unroll(4):
            v32 = pl.reg.convert(pl.reg.load(fp8, frag * 128, lanes=128), dtype=pl.FP32)
            v = pl.reg.convert(v32, dtype=pl.BF16, rounding="R", saturate=False)
            g = pl.reg.adds(groups, pl.cast(96 + frag * 4, pl.UINT16), mask)
            scales = pl.reg.interpret_cast(pl.reg.gather_lanes(codes, g), dtype=pl.BF16)
            _stored = pl.reg.store(out, frag * 128, pl.reg.mul(v, scales, mask), mask)
    pl.store(pl.tile.reshape(out, [1, 512]), [dest, 0], kv)


@pl.jit.inline(auto_scope=False)
def _main_batch_kind(slots: pl.Tile[[MAIN_BATCH_ROWS], pl.INT32, pl.Mem.Vec]):
    """Return 0 for padding, 1 for consecutive tiles and 2 for a mixed batch."""
    result = pl.tile.create([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        index = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
        zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        errors = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        live = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for tile in pl.unroll(MAIN_BATCH_ROWS // MAIN_ROW_TILE):
            actual = pl.reg.load(slots, tile * MAIN_ROW_TILE, lanes=64)
            first = pl.reg.gather_lanes(actual, zero)
            expected = pl.reg.add(first, index, mask)
            mismatch = pl.reg.compare(actual, expected, mask, predicate="ne")
            missing = pl.reg.compares(actual, 0, mask, predicate="lt")
            live = pl.reg.select(missing, live, one)
            errors = pl.reg.select(mismatch, one, errors)
            errors = pl.reg.select(missing, one, errors)
        failures = pl.reg.broadcast(pl.reg.reduce_max(errors, mask), lanes=64, dtype=pl.FP32)
        present = pl.reg.broadcast(pl.reg.reduce_max(live, mask), lanes=64, dtype=pl.FP32)
        kind = pl.reg.mul(present, pl.reg.add(one, failures, mask), mask)
        _check = pl.reg.store(result, 0, kind, mask)
    return pl.tile.read(result, [0])


@pl.jit.inline(auto_scope=False)
def _read_main_tiles(
    flat: pl.Tensor, ids: pl.Tile[[MAIN_BATCH_ROWS], pl.INT32, pl.Mem.Vec], kv: pl.Tensor,
    dest: pl.Scalar[pl.INDEX], rows: pl.constexpr,
):
    """Check all tiles in UB before walking the contiguous runs of irregular tiles."""
    flags = pl.tile.create([rows], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        index = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
        zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        ok = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        bad = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for tile in pl.unroll(rows // MAIN_ROW_TILE):
            actual = pl.reg.load(ids, tile * MAIN_ROW_TILE, lanes=64)
            first = pl.reg.gather_lanes(actual, zero)
            missing = pl.reg.compares(first, 0, mask, predicate="lt")
            expected = pl.reg.select(missing, first, pl.reg.add(first, index, mask))
            mismatch = pl.reg.compare(actual, expected, mask, predicate="ne")
            errors = pl.reg.select(mismatch, bad, ok)
            status = pl.reg.broadcast(pl.reg.reduce_max(errors, mask), lanes=64, dtype=pl.FP32)
            _check = pl.reg.store(flags, tile * MAIN_ROW_TILE, status, mask)
    for part in pl.range(0, rows, MAIN_ROW_TILE):
        if pl.tile.read(flags, [part]) == 0.0:
            first = pl.tile.read(ids, [part])
            if first >= 0:
                _materialize_main(
                    flat, pl.cast(first, pl.INDEX), kv, dest + part, MAIN_ROW_TILE, MAIN_ROW_TILE, False,
                )
        else:
            lane = 0
            while lane < MAIN_ROW_TILE:
                slot = pl.tile.read(ids, [part + lane])
                span = 1
                if slot >= 0:
                    scanning = True
                    while lane + span < MAIN_ROW_TILE and scanning:
                        if pl.tile.read(ids, [part + lane + span]) == slot + span:
                            span = span + 1
                        else:
                            scanning = False
                    _materialize_main(
                        flat, pl.cast(slot, pl.INDEX), kv, dest + part + lane, MAIN_ROW_TILE, span, False,
                    )
                lane = lane + span
    return kv


@pl.jit.inline(auto_scope=False)
def load_kv_cache_page(pool: pl.Tensor, slots: pl.Tensor, kv: pl.Tensor, offset: pl.Scalar[pl.INDEX],
                       count: pl.Scalar[pl.INDEX], fp4: pl.constexpr):
    """Slots are ordered physical source rows for this segment, not per-query top-k."""
    flat = pl.reshape(pool, [pl.tensor.dim(pool, 0) * pl.tensor.dim(pool, 1), pl.tensor.dim(pool, 3)])
    cores = pl.system.available_aiv_count()
    workers = pl.max(1, pl.min(count, cores))
    batched = pl.cast(0, pl.INDEX)
    grouped = pl.cast(0, pl.INDEX)
    if fp4:
        # A full tile and a tail row each need one lane in their respective loops.
        tiles = count // MAIN_ROW_TILE
        batched = tiles * MAIN_ROW_TILE
        workers = pl.max(1, pl.min(cores, pl.max(tiles, count - batched)))
        # A partial final batch still gives every AIV work.
        if (count + MAIN_BATCH_ROWS - 1) // MAIN_BATCH_ROWS >= cores:
            grouped = batched // MAIN_BATCH_ROWS * MAIN_BATCH_ROWS
    with pl.spmd(workers, name_hint="load_kv_cache_page") as loaded:
        lane = pl.tile.get_block_idx()
        if fp4:
            for start in pl.range(lane * MAIN_BATCH_ROWS, grouped, workers * MAIN_BATCH_ROWS):
                packet = pl.load(slots, [start], [MAIN_BATCH_ROWS], target_memory=pl.Mem.Vec)
                kind = _main_batch_kind(packet)
                if kind == 1.0:
                    for part in pl.pipeline(0, MAIN_BATCH_ROWS, MAIN_ROW_TILE, stage=2):
                        src = pl.tile.read(packet, [part])
                        _materialize_main(
                            flat, pl.cast(src, pl.INDEX), kv, offset + start + part, MAIN_ROW_TILE, MAIN_ROW_TILE,
                            count > MAIN_CACHEABLE_ROWS,
                        )
                elif kind == 2.0:
                    _mixed = _read_main_tiles(flat, packet, kv, offset + start, MAIN_BATCH_ROWS)
            for base in pl.range(grouped + lane * MAIN_ROW_TILE, batched, workers * MAIN_ROW_TILE):
                # Use the same UB view for both paths, loading exactly one tile here.
                ids = pl.load(slots, [base], [MAIN_BATCH_ROWS], valid_shape=[MAIN_ROW_TILE], target_memory=pl.Mem.Vec)
                _single = _read_main_tiles(flat, ids, kv, offset + base, MAIN_ROW_TILE)
        for row in pl.range(batched + lane, count, workers):
            slot = pl.read(slots, [row])
            if slot >= 0:
                if fp4:
                    _materialize_main(flat, pl.cast(slot, pl.INDEX), kv, offset + row, 1, 1, False)
                else:
                    _materialize_window_row(flat, pl.cast(slot, pl.INDEX), kv, offset + row)
            elif not fp4:
                # This SWA slice may still contain a previous layer's history.
                kv[offset + row:offset + row + 1, :] = pl.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
    return loaded


@pl.jit.inline(auto_scope=False)
def kv_norm_rope(
    projection: pl.Tensor, weight: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    current_kv: pl.Tensor, workspace: pl.Tensor, offset: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX],
    source_column: pl.constexpr, worker_limit: pl.Scalar[pl.INDEX], write_workspace: pl.constexpr,
    rope_positions: pl.Tensor,
):
    """Stage the transformed current rows before window cache quantization."""
    tiles = (count + WINDOW_ROW_TILE - 1) // WINDOW_ROW_TILE
    workers = pl.max(1, pl.min(tiles, pl.min(worker_limit, pl.system.available_aiv_count())))
    with pl.spmd(workers, name_hint="kv_norm_rope") as current_ready:
        worker = pl.tile.get_block_idx()
        gamma = pl.load(weight, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
        for block in pl.range(worker, tiles, workers):
            row = block * WINDOW_ROW_TILE
            n = pl.min(WINDOW_ROW_TILE, count - row)
            a = pl.load(projection, [row, source_column], [WINDOW_ROW_TILE, HEAD_DIM],
                        valid_shape=[n, HEAD_DIM], target_memory=pl.Mem.Vec)
            c = pl.tile.full([WINDOW_ROW_TILE, 32], dtype=pl.FP32, value=1.0)
            s = pl.tile.full([WINDOW_ROW_TILE, 32], dtype=pl.FP32, value=0.0)
            for lane in pl.range(n):
                position = pl.read(rope_positions, [row + lane])
                if position >= 0:
                    c = pl.tile.gather_row(c, cos, [lane, 0], [position, 0], [1, 32])
                    s = pl.tile.gather_row(s, sin, [lane, 0], [position, 0], [1, 32])
            a = pl.set_validshape(a, WINDOW_ROW_TILE, HEAD_DIM)
            values = _window_transform(pl.tile.reshape(a, [WINDOW_ROW_TILE * HEAD_DIM]), gamma,
                                       pl.tile.reshape(c, [WINDOW_ROW_TILE * 32]),
                                       pl.tile.reshape(s, [WINDOW_ROW_TILE * 32]), n, WINDOW_ROW_TILE)
            valid = pl.set_validshape(pl.tile.reshape(values, [WINDOW_ROW_TILE, HEAD_DIM]), n, HEAD_DIM)
            pl.store(valid, [row, 0], current_kv)
            if write_workspace:
                pl.store(valid, [offset + row, 0], workspace)
    return current_ready


@pl.jit.inline(auto_scope=False)
def prefill_window_kv(
    window: pl.Tensor, history_slots: pl.Tensor, history_count: pl.Scalar[pl.INDEX],
    projection: pl.Tensor, weight: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    store_slots: pl.Tensor[[T_DYN], pl.INT32], current_count: pl.Scalar[pl.INDEX], kv: pl.Tensor,
    source_column: pl.constexpr, worker_limit: pl.Scalar[pl.INDEX],
    rope_positions: pl.Tensor,
):
    """Snapshot history and stage current rows before overwriting overlapping ring slots."""
    history_loaded = load_kv_cache_page(window, history_slots, kv, 0, history_count, False)
    # Cache publication can outlive attention's use of the shared workspace.
    current_kv = pl.create_tensor([pl.max(1, current_count), HEAD_DIM], dtype=pl.BF16)
    current_ready = kv_norm_rope(
        projection, weight, cos, sin, current_kv, kv, history_count, current_count,
        source_column, worker_limit, True,
        rope_positions=rope_positions,
    )
    cache_bytes = pl.reshape(window, [1, pl.tensor.dim(window, 0) * pl.tensor.dim(window, 1) * WINDOW_CACHE_BYTES])
    tiles = (current_count + WINDOW_ROW_TILE - 1) // WINDOW_ROW_TILE
    workers = pl.max(1, pl.min(tiles, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="store_swa_kv_cache", deps=[history_loaded, current_ready]):
        _stored = store_swa_kv_cache_resolved(current_kv, store_slots, cache_bytes, current_count)
    return kv


@pl.jit.inline(auto_scope=False)
def prepare_prefill_main(compressed: pl.Tensor, slots: pl.Tensor, count: pl.Scalar[pl.INDEX],
                         kv: pl.Tensor, main_offset: pl.Scalar[pl.INDEX]):
    """Called by a KV source after publication. Consumers keep this slice until the next source."""
    _loaded = load_kv_cache_page(compressed, slots, kv, main_offset, count, True)
    return kv


@pl.jit.inline(auto_scope=False)
def use_short_qb_tile(rows: pl.Scalar[pl.INDEX]):
    """Use M144 when one or two tiles save a weight pass over M128."""
    # Target 140/280-row replay. Longer grids amortize the saved pass over more narrow N panels.
    passes = (rows + PREFILL_QB_SHORT_M_TILE - 1) // PREFILL_QB_SHORT_M_TILE
    return passes <= 2 and rows > passes * 128


@pl.jit.inline(auto_scope=False)
def qb_proj(
    payload: pl.Tensor,
    packed_weight: pl.Tensor,
    activation_scale: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    row_start: pl.Scalar[pl.INDEX],
    M_TILE: pl.constexpr,
    N_TILE: pl.constexpr,
    K_TILE: pl.constexpr,
    max_workers: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID],
):
    """Project unrotated Q with the same MX pipeline for full and partial row tiles."""
    n_tiles = width // N_TILE
    # Narrow outputs spread single panels across workers before grouping four for prefetch.
    if n_tiles % 4 == 0 and n_tiles >= 4 * max_workers:
        # Halve N to fit both accumulators with the taller M tile.
        short_rows = use_short_qb_tile(rows)
        if M_TILE == 128 and N_TILE == 256 and short_rows:
            output = _qb_proj_wave(
                payload, packed_weight, activation_scale, weight_scale, output, rows, width, row_start,
                PREFILL_QB_SHORT_M_TILE, 128, K_TILE, max_workers, 4, ready,
            )
        else:
            output = _qb_proj_wave(
                payload, packed_weight, activation_scale, weight_scale, output, rows, width, row_start,
                M_TILE, N_TILE, K_TILE, max_workers, 4, ready,
            )
    else:
        output = _qb_proj_wave(
            payload, packed_weight, activation_scale, weight_scale, output, rows, width, row_start,
            M_TILE, N_TILE, K_TILE, max_workers, 1, ready,
        )
    return output


@pl.jit.inline(auto_scope=False)
def _qb_proj_wave(
    payload: pl.Tensor,
    packed_weight: pl.Tensor,
    activation_scale: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    row_start: pl.Scalar[pl.INDEX],
    M_TILE: pl.constexpr,
    N_TILE: pl.constexpr,
    K_TILE: pl.constexpr,
    max_workers: pl.constexpr,
    panels_per_wave: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID],
):
    """Divide the M/N grid into contiguous groups of panels, reusing A across each row."""
    weight: pl.Tensor[[Q_LORA, packed_weight.shape[1]], pl.FP8E4M3FN, pl.NZ] = packed_weight[:, :]
    scale_rows = pl.tensor.dim(activation_scale, 1) // 40
    scale_matrix = pl.reshape(activation_scale, [scale_rows, 40])
    bands = weight_scale.shape[1] // 16
    b_packed = pl.tensor.view(weight_scale, [bands, 16 * 40], layout=pl.ND)
    waves_per_row = width // N_TILE // panels_per_wave
    row_tiles = (rows + M_TILE - 1) // M_TILE
    total_waves = row_tiles * waves_per_row
    workers = pl.max(1, pl.min(total_waves, pl.min(max_workers, pl.system.available_cluster_count())))
    with pl.spmd(workers, name_hint="qb_proj", sync_start=False, deps=[ready]):
        worker = pl.tile.get_block_idx()
        first = worker * total_waves // workers
        last = (worker + 1) * total_waves // workers
        # The grid may be empty when the requested width contains no complete N tile.
        row_stride = pl.max(1, waves_per_row)
        for block_row in pl.range(first // row_stride, (last + row_stride - 1) // row_stride):
            row = block_row * M_TILE
            first_wave = pl.max(0, first - block_row * row_stride)
            last_wave = pl.min(waves_per_row, last - block_row * row_stride)
            valid_rows = pl.min(M_TILE, rows - row)
            load_rows = pl.min(M_TILE, pl.tensor.dim(payload, 0) - row)
            payload_block = pl.tensor.view(payload, [M_TILE, Q_LORA], offsets=[row, 0])
            activation = pl.load(payload_block, [0, 0], [M_TILE, Q_LORA], valid_shape=[load_rows, Q_LORA],
                                 target_memory=pl.Mem.Mat)
            activation = pl.set_validshape(activation, M_TILE, Q_LORA)
            packed_scale = pl.tensor.view(scale_matrix, [M_TILE, 40], offsets=[row, 0])
            scale_view = pl.tensor.view(packed_scale, [M_TILE, 40], layout=pl.MX_A_ZZ)
            scale_a = pl.load(scale_view, [0, 0], [M_TILE, 40], valid_shape=[load_rows, 40],
                              target_memory=pl.Mem.Mat)
            scale_a = pl.set_validshape(scale_a, M_TILE, 40)
            # Keep the first pair resident when four K fragments fit in L0A.
            if M_TILE <= 128:
                a_k0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("qb_a0"), pl.Mem.Left] = pl.tile.extract(
                    activation, 0, 0, [M_TILE, K_TILE], target_memory=pl.Mem.Left,
                )
                sa_k0: pl.Tile[[M_TILE, K_TILE // 32], pl.FP8E8M0, pl.MemRef("qb_sa0"), pl.Mem.LeftScale] = pl.tile.extract(
                    scale_a, 0, 0, [M_TILE, K_TILE // 32], target_memory=pl.Mem.LeftScale,
                )
                a_k1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("qb_a3"), pl.Mem.Left] = pl.tile.extract(
                    activation, 0, K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left,
                )
                sa_k1: pl.Tile[[M_TILE, K_TILE // 32], pl.FP8E8M0, pl.MemRef("qb_sa3"), pl.Mem.LeftScale] = pl.tile.extract(
                    scale_a, 0, K_TILE // 32, [M_TILE, K_TILE // 32], target_memory=pl.Mem.LeftScale,
                )
            for wave in pl.range(first_wave, last_wave):
                col_base = wave * panels_per_wave * N_TILE
                band = pl.tensor.view(b_packed, [N_TILE // 16, 16 * 40], offsets=[col_base // 16, 0])
                scale_view_b = pl.tensor.view(band, [40, N_TILE], layout=pl.MX_B_NN)
                scale_b = pl.load(scale_view_b, [0, 0], [40, N_TILE], target_memory=pl.Mem.Mat)
                w0: pl.Tile[[2 * K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[0], pl.Mem.Mat] = pl.load(
                    weight, [0, col_base], [2 * K_TILE, N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                )
                w1: pl.Tile[[2 * K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[1], pl.Mem.Mat] = pl.load(
                    weight, [2 * K_TILE, col_base], [2 * K_TILE, N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                )
                w2: pl.Tile[[2 * K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[2], pl.Mem.Mat] = pl.load(
                    weight, [2 * (2 * K_TILE), col_base], [2 * K_TILE, N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                )
                w3: pl.Tile[[2 * K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[3], pl.Mem.Mat] = pl.load(
                    weight, [3 * (2 * K_TILE), col_base], [2 * K_TILE, N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                )
                # Prefetch the next N panel while the current K strip is in flight.
                for panel in pl.unroll(panels_per_wave):
                    col = col_base + panel * N_TILE
                    next_col = col + N_TILE
                    next_scale = scale_b
                    w = w0
                    if M_TILE > 128:
                        # Reuse the two streaming slots for the first pair on every panel.
                        a_k0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("qb_a1"), pl.Mem.Left] = pl.tile.extract(
                            activation, 0, 0, [M_TILE, K_TILE], target_memory=pl.Mem.Left,
                        )
                        sa_k0: pl.Tile[[M_TILE, K_TILE // 32], pl.FP8E8M0, pl.MemRef("qb_sa1"), pl.Mem.LeftScale] = pl.tile.extract(
                            scale_a, 0, 0, [M_TILE, K_TILE // 32], target_memory=pl.Mem.LeftScale,
                        )
                        a_k1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("qb_a2"), pl.Mem.Left] = pl.tile.extract(
                            activation, 0, K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left,
                        )
                        sa_k1: pl.Tile[[M_TILE, K_TILE // 32], pl.FP8E8M0, pl.MemRef("qb_sa2"), pl.Mem.LeftScale] = pl.tile.extract(
                            scale_a, 0, K_TILE // 32, [M_TILE, K_TILE // 32], target_memory=pl.Mem.LeftScale,
                        )
                    b0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_b0"), pl.Mem.Right] = pl.tile.extract(
                        w, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right,
                    )
                    sb0: pl.Tile[[K_TILE // 32, N_TILE], pl.FP8E8M0, pl.MemRef("qb_sb0"), pl.Mem.RightScale] = pl.tile.extract(
                        scale_b, 0, 0, [K_TILE // 32, N_TILE], target_memory=pl.Mem.RightScale,
                    )
                    b1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_b1"), pl.Mem.Right] = pl.tile.extract(
                        w, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right,
                    )
                    sb1: pl.Tile[[K_TILE // 32, N_TILE], pl.FP8E8M0, pl.MemRef("qb_sb1"), pl.Mem.RightScale] = pl.tile.extract(
                        scale_b, K_TILE // 32, 0, [K_TILE // 32, N_TILE], target_memory=pl.Mem.RightScale,
                    )
                    acc: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[panel % 2], pl.Mem.Acc] = pl.matmul_mx(a_k0, sa_k0, b0, sb0)
                    acc = pl.matmul_mx_acc(acc, a_k1, sa_k1, b1, sb1)
                    w4: pl.Tile[[2 * K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[panel % 4], pl.Mem.Mat] = pl.load(
                        weight, [4 * (2 * K_TILE), col], [2 * K_TILE, N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                    )
                    for pair in pl.unroll(1, 5):
                        if pair == 1:
                            w = w1
                        elif pair == 2:
                            w = w2
                        elif pair == 3:
                            w = w3
                        else:
                            w = w4
                        a0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("qb_a1"), pl.Mem.Left] = pl.tile.extract(
                            activation, 0, (2 * pair + 0) * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left,
                        )
                        b0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_b0"), pl.Mem.Right] = pl.tile.extract(
                            w, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right,
                        )
                        sa0: pl.Tile[[M_TILE, K_TILE // 32], pl.FP8E8M0, pl.MemRef("qb_sa1"), pl.Mem.LeftScale] = pl.tile.extract(
                            scale_a, 0, (2 * pair + 0) * (K_TILE // 32), [M_TILE, K_TILE // 32], target_memory=pl.Mem.LeftScale,
                        )
                        sb0: pl.Tile[[K_TILE // 32, N_TILE], pl.FP8E8M0, pl.MemRef("qb_sb0"), pl.Mem.RightScale] = pl.tile.extract(
                            scale_b, (2 * pair + 0) * (K_TILE // 32), 0, [K_TILE // 32, N_TILE], target_memory=pl.Mem.RightScale,
                        )
                        a1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("qb_a2"), pl.Mem.Left] = pl.tile.extract(
                            activation, 0, (2 * pair + 1) * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left,
                        )
                        b1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_b1"), pl.Mem.Right] = pl.tile.extract(
                            w, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right,
                        )
                        sa1: pl.Tile[[M_TILE, K_TILE // 32], pl.FP8E8M0, pl.MemRef("qb_sa2"), pl.Mem.LeftScale] = pl.tile.extract(
                            scale_a, 0, (2 * pair + 1) * (K_TILE // 32), [M_TILE, K_TILE // 32], target_memory=pl.Mem.LeftScale,
                        )
                        sb1: pl.Tile[[K_TILE // 32, N_TILE], pl.FP8E8M0, pl.MemRef("qb_sb1"), pl.Mem.RightScale] = pl.tile.extract(
                            scale_b, (2 * pair + 1) * (K_TILE // 32), 0, [K_TILE // 32, N_TILE], target_memory=pl.Mem.RightScale,
                        )
                        acc = pl.matmul_mx_acc(acc, a0, sa0, b0, sb0)
                        acc = pl.matmul_mx_acc(acc, a1, sa1, b1, sb1)
                        if panel + 1 < panels_per_wave:
                            if pair == 1:
                                w0: pl.Tile[[2 * K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[(panel + 1) % 4], pl.Mem.Mat] = pl.load(
                                    weight, [0, next_col], [2 * K_TILE, N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                                )
                            elif pair == 2:
                                w1: pl.Tile[[2 * K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[(panel + 2) % 4], pl.Mem.Mat] = pl.load(
                                    weight, [2 * K_TILE, next_col], [2 * K_TILE, N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                                )
                                band = pl.tensor.view(b_packed, [N_TILE // 16, 16 * 40], offsets=[next_col // 16, 0])
                                scale_view_b = pl.tensor.view(band, [40, N_TILE], layout=pl.MX_B_NN)
                                next_scale = pl.load(scale_view_b, [0, 0], [40, N_TILE], target_memory=pl.Mem.Mat)
                            elif pair == 3:
                                w2: pl.Tile[[2 * K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[(panel + 3) % 4], pl.Mem.Mat] = pl.load(
                                    weight, [2 * (2 * K_TILE), next_col], [2 * K_TILE, N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                                )
                            else:
                                w3: pl.Tile[[2 * K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[(panel + 4) % 4], pl.Mem.Mat] = pl.load(
                                    weight, [3 * (2 * K_TILE), next_col], [2 * K_TILE, N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                                )
                    valid_acc = pl.set_validshape(acc, valid_rows, N_TILE)
                    output = pl.store(valid_acc, [row_start + row, col], output)
                    scale_b = next_scale
    return output


@pl.jit.inline(auto_scope=False)
def kv_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_projection: pl.Tensor,
    tokens: pl.Scalar[pl.INT32],
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    max_workers: pl.constexpr,
    prefetch_four_panels: pl.constexpr,
    heads: pl.constexpr,
    name_hint: pl.constexpr,
):
    """Project packed KV weights, writing each head to its own contiguous token range."""
    panel_k = 2 * k_tile
    groups = k_tile // 32
    scale_width = D // 32
    activation_bytes = pl.tensor.dim(scales, 1)
    a_bytes = pl.tensor.view(scales, [activation_bytes], layout=pl.ND)
    b_bytes = pl.tensor.view(wkv_scale, [scale_width * heads * HEAD_DIM], layout=pl.ND)
    nz_weight: pl.Tensor[[D, heads * HEAD_DIM], pl.FP8E4M3FN, pl.NZ] = wkv[:, :]
    columns = heads * HEAD_DIM // n_tile
    tasks = ((tokens + m_tile - 1) // m_tile) * columns
    workers = pl.max(pl.min(tasks, pl.min(max_workers, pl.system.available_cluster_count())), 1)
    # Assign row-major tiles round-robin across the group.
    for worker in pl.spmd(workers, name_hint=name_hint):
        for task in pl.range(worker, tasks, pl.tile.get_block_num()):
            row = task // columns * m_tile
            col = task % columns * n_tile
            valid_rows = pl.min(m_tile, tokens - row)
            a_window = pl.tensor.view(a_bytes, [m_tile * scale_width], offsets=[row * scale_width])
            a_scales = pl.tensor.view(a_window, [m_tile, scale_width], layout=pl.MX_A_ZZ)
            b_window = pl.tensor.view(b_bytes, [n_tile * scale_width], offsets=[col * scale_width])
            b_scales = pl.tensor.view(b_window, [scale_width, n_tile], layout=pl.MX_B_NN)
            if prefetch_four_panels:
                # Prefetch four K payload panels per cycle and reuse the scale tiles across cycles.
                acc = pl.tile.create([m_tile, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                full_sa = pl.load(a_scales, [0, 0], [m_tile, D // 32], target_memory=pl.Mem.Mat)
                full_sb = pl.load(b_scales, [0, 0], [D // 32, n_tile], target_memory=pl.Mem.Mat)
                for slot in pl.unroll(2):
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                for cycle in pl.range(D // (4 * k_tile)):
                    # Keep four payload panels per operand in contiguous L1 slots.
                    if cycle > 0:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                    k = cycle * (4 * k_tile)
                    a0: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("kv_decode_a", slots=4)[0], pl.Mem.Mat] = pl.load(payload, [row, k], [m_tile, k_tile], target_memory=pl.Mem.Mat)
                    b0: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("kv_decode_b", slots=4)[0], pl.Mem.Mat] = pl.load(nz_weight, [k, col], [k_tile, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    if cycle > 0:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                    k = cycle * (4 * k_tile) + k_tile
                    a1: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("kv_decode_a", slots=4)[1], pl.Mem.Mat] = pl.load(payload, [row, k], [m_tile, k_tile], target_memory=pl.Mem.Mat)
                    b1: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("kv_decode_b", slots=4)[1], pl.Mem.Mat] = pl.load(nz_weight, [k, col], [k_tile, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if cycle > 0:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                    k = cycle * (4 * k_tile) + 2 * k_tile
                    a2: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("kv_decode_a", slots=4)[2], pl.Mem.Mat] = pl.load(payload, [row, k], [m_tile, k_tile], target_memory=pl.Mem.Mat)
                    b2: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("kv_decode_b", slots=4)[2], pl.Mem.Mat] = pl.load(nz_weight, [k, col], [k_tile, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
                    if cycle > 0:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                    k = cycle * (4 * k_tile) + 3 * k_tile
                    a3: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("kv_decode_a", slots=4)[3], pl.Mem.Mat] = pl.load(payload, [row, k], [m_tile, k_tile], target_memory=pl.Mem.Mat)
                    b3: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("kv_decode_b", slots=4)[3], pl.Mem.Mat] = pl.load(nz_weight, [k, col], [k_tile, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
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
                        k_group = (cycle * 4 + bank) * groups
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                        left: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("kv_decode_left", slots=2)[slot], pl.Mem.Left] = pl.tile.extract(a, 0, 0, [m_tile, k_tile], target_memory=pl.Mem.Left)
                        # A5 derives the MX scale address from the payload address divided by 16.
                        left_scale: pl.Tile[[m_tile, k_tile // 32], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2 * slot], pl.Mem.LeftScale] = pl.tile.extract(full_sa, 0, k_group, [m_tile, k_tile // 32], target_memory=pl.Mem.LeftScale)
                        right: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("kv_decode_right", slots=2)[slot], pl.Mem.Right] = pl.tile.extract(b, 0, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                        right_scale: pl.Tile[[k_tile // 32, n_tile], pl.FP8E8M0, pl.MemRef("kv_decode_right_scale", slots=3)[2 * slot], pl.Mem.RightScale] = pl.tile.extract(full_sb, k_group, 0, [k_tile // 32, n_tile], target_memory=pl.Mem.RightScale)
                        if cycle + 1 < D // (4 * k_tile):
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
                # Prime the first L1 bank with one payload panel and two scale fragments per operand.
                acc = pl.tile.create([m_tile, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                a: pl.Tile[[m_tile, panel_k], pl.FP8E4M3FN, pl.MemRef("kv_panel_a", slots=2)[0], pl.Mem.Mat] = pl.load(payload, [row, 0], [m_tile, panel_k], target_memory=pl.Mem.Mat)
                b: pl.Tile[[panel_k, n_tile], pl.FP8E4M3FN, pl.MemRef("kv_panel_b", slots=2)[0], pl.Mem.Mat] = pl.load(nz_weight, [0, col], [panel_k, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                sa_lo: pl.Tile[[m_tile, groups], pl.FP8E8M0, pl.MemRef("kv_panel_sa", slots=4)[0], pl.Mem.Mat] = pl.load(a_scales, [0, 0], [m_tile, groups], target_memory=pl.Mem.Mat)
                sb_lo: pl.Tile[[groups, n_tile], pl.FP8E8M0, pl.MemRef("kv_panel_sb", slots=4)[0], pl.Mem.Mat] = pl.load(b_scales, [0, 0], [groups, n_tile], target_memory=pl.Mem.Mat)
                sa_hi: pl.Tile[[m_tile, groups], pl.FP8E8M0, pl.MemRef("kv_panel_sa", slots=4)[1], pl.Mem.Mat] = pl.load(a_scales, [0, groups], [m_tile, groups], target_memory=pl.Mem.Mat)
                sb_hi: pl.Tile[[groups, n_tile], pl.FP8E8M0, pl.MemRef("kv_panel_sb", slots=4)[1], pl.Mem.Mat] = pl.load(b_scales, [groups, 0], [groups, n_tile], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                for slot in pl.unroll(2):
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                # Load the next panel while the cube consumes the current bank.
                for step in pl.unroll(D // (2 * k_tile)):
                    bank = step % 2
                    next_bank = (step + 1) % 2
                    next_a, next_b = a, b
                    next_sa_lo, next_sb_lo = sa_lo, sb_lo
                    next_sa_hi, next_sb_hi = sa_hi, sb_hi
                    if step + 1 < D // (2 * k_tile):
                        if step > 0:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, next_bank, core_type=pl.KernelType.AIC)
                        next_k = (step + 1) * panel_k
                        next_group = next_k // 32
                        next_a: pl.Tile[[m_tile, panel_k], pl.FP8E4M3FN, pl.MemRef("kv_panel_a", slots=2)[next_bank], pl.Mem.Mat] = pl.load(payload, [row, next_k], [m_tile, panel_k], target_memory=pl.Mem.Mat)
                        next_b: pl.Tile[[panel_k, n_tile], pl.FP8E4M3FN, pl.MemRef("kv_panel_b", slots=2)[next_bank], pl.Mem.Mat] = pl.load(nz_weight, [next_k, col], [panel_k, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        next_sa_lo: pl.Tile[[m_tile, groups], pl.FP8E8M0, pl.MemRef("kv_panel_sa", slots=4)[2 * next_bank], pl.Mem.Mat] = pl.load(a_scales, [0, next_group], [m_tile, groups], target_memory=pl.Mem.Mat)
                        next_sb_lo: pl.Tile[[groups, n_tile], pl.FP8E8M0, pl.MemRef("kv_panel_sb", slots=4)[2 * next_bank], pl.Mem.Mat] = pl.load(b_scales, [next_group, 0], [groups, n_tile], target_memory=pl.Mem.Mat)
                        next_sa_hi: pl.Tile[[m_tile, groups], pl.FP8E8M0, pl.MemRef("kv_panel_sa", slots=4)[2 * next_bank + 1], pl.Mem.Mat] = pl.load(a_scales, [0, next_group + groups], [m_tile, groups], target_memory=pl.Mem.Mat)
                        next_sb_hi: pl.Tile[[groups, n_tile], pl.FP8E8M0, pl.MemRef("kv_panel_sb", slots=4)[2 * next_bank + 1], pl.Mem.Mat] = pl.load(b_scales, [next_group + groups, 0], [groups, n_tile], target_memory=pl.Mem.Mat)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, next_bank, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                    for half in pl.unroll(2):
                        sa = sa_lo
                        sb = sb_lo
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, half, core_type=pl.KernelType.AIC)
                        if half == 0:
                            left: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("kv_left", slots=2)[0], pl.Mem.Left] = pl.tile.extract(a, 0, 0, [m_tile, k_tile], target_memory=pl.Mem.Left)
                            right: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("kv_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b, 0, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                        else:
                            sa = sa_hi
                            sb = sb_hi
                            left: pl.Tile[[m_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("kv_left", slots=2)[1], pl.Mem.Left] = pl.tile.extract(a, 0, k_tile, [m_tile, k_tile], target_memory=pl.Mem.Left)
                            right: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("kv_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b, k_tile, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                        left_scale = pl.tile.move(sa, target_memory=pl.Mem.LeftScale)
                        right_scale = pl.tile.move(sb, target_memory=pl.Mem.RightScale)
                        if half == 1 and step + 2 < D // (2 * k_tile):
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, half, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, half, core_type=pl.KernelType.AIC)
                        if step == 0 and half == 0:
                            acc = pl.matmul_mx(left, left_scale, right, right_scale)
                        else:
                            acc = pl.matmul_mx_acc(acc, left, left_scale, right, right_scale)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, half, core_type=pl.KernelType.AIC)
                    a, b = next_a, next_b
                    sa_lo, sb_lo = next_sa_lo, next_sb_lo
                    sa_hi, sb_hi = next_sa_hi, next_sb_hi
                for slot in pl.unroll(2):
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
            valid = pl.set_validshape(acc, valid_rows, n_tile)
            if heads > 1:
                layer_row = col // HEAD_DIM * tokens + row
                kv_projection = pl.store(valid, [layer_row, col % HEAD_DIM], kv_projection)
            else:
                kv_projection = pl.store(valid, [row, col], kv_projection)
            # Finish this tile before reusing the L1 banks and L0C accumulator.
            if task + pl.tile.get_block_num() < tasks:
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
        # Drain all AIC pipes before returning to the calendar loop.
        pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
    return kv_projection


@pl.jit
def qkv_test(
    payload: pl.Tensor[[QA_INPUT_ROWS, D], pl.FP8E4M3FN],
    scales: pl.Tensor[[1, QA_SCALE_COLS], pl.FP8E8M0],
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    wkv: pl.Tensor[[D, 512], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, 512], pl.FP8E8M0, pl.MX_B_NN],
    query_latent: pl.InOut[pl.Tensor],
    query: pl.InOut[pl.Tensor],
    kv_projection: pl.InOut[pl.Tensor],
    scale_codes: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
):
    payload.bind_dynamic(0, QA_INPUT_ROWS)
    scales.bind_dynamic(1, QA_SCALE_COLS)
    pl.system.set_outer_calendar_hash(pl.cast(QA_INPUT_ROWS, pl.INT64) * 1315423911 + num_tokens)
    _, qb_scales = q_proj(
        payload, scales, wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
        query_latent, query, num_tokens,
        80, 64, 256, NATIVE_VALIDATION_WORKERS,
        80, Q_B_N_TILE, 128, NATIVE_VALIDATION_WORKERS,
    )
    kv_proj(
        payload, scales, wkv, wkv_scale, kv_projection, num_tokens,
        m_tile=PROJ_M_TILE, n_tile=KV_N_TILE, k_tile=256, max_workers=NATIVE_VALIDATION_WORKERS, prefetch_four_panels=True,
        heads=1, name_hint="proj_kv",
    )
    # Export packed Q-B scale bytes for validation before the Q-B output truncates padding.
    with pl.spmd(1, name_hint="export_qb_scales"):
        for block in pl.range(pl.tile.get_block_idx(), pl.tensor.dim(payload, 0) // MX_M_TILE, pl.tile.get_block_num()):
            offset = block * MX_M_TILE * (Q_LORA // 32)
            codes = pl.load(qb_scales, [0, offset], [1, MX_M_TILE * (Q_LORA // 32)], target_memory=pl.Mem.Vec)
            pl.store(pl.reinterpret_view(codes, pl.UINT8), [0, offset], scale_codes)
    return query_latent, query, kv_projection, scale_codes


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
    scale_bytes = pl.tensor.view(weights, [QKV_WIDTH * (D // 32)], offsets=[DOWN_SCALE_OFFSET])
    # Two bytes per scale pair preserve the packed GM layout in the NZ load.
    wkv_scale = pl.tensor.view(scale_bytes, [D // 64, 2 * QKV_WIDTH])
    valid_m = pl.tensor.dim(query, 0)
    columns = QKV_WIDTH // down_n_tile
    tasks = (rows // down_m_tile) * columns
    if rows <= 32:
        # A narrow Down tile fits four K512 panels plus one scale window.
        down_bytes = pl.tensor.view(weights, [QKV_WIDTH * D], offsets=[0])
        matrix = pl.tensor.view(down_bytes, [QKV_WIDTH, D])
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
    # Drain all AIC pipes before returning to the calendar loop.
    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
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
        down_weight_bytes = pl.tensor.view(weights, [QKV_WIDTH * D], offsets=[0])
        down_weights = pl.tensor.view(down_weight_bytes, [QKV_WIDTH, D])
        down_tiles_n = QKV_WIDTH // down_n_tile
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
        slot_count = pl.tensor.dim(cache, 0) * WINDOW_PAGE_SIZE
        cache_flat = pl.tensor.view(cache, [slot_count, WINDOW_CACHE_BYTES])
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
                    xf_entry = pl.tile.slice(output_rows, [1, 544], [xf_index, 0], valid_shape=[1, WINDOW_CACHE_BYTES])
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
    down = pl.create_tensor([rows, QKV_WIDTH], dtype=pl.BF16)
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


# Multi-tile decode uses a padded intermediate buffer and distributes both
# projections across the available clusters. Both query widths divide
# evenly into the selected column tiles, including on partial allocations.
@pl.jit.inline(auto_scope=False)
def _stream_q_transform_panel(
    source: pl.Tile[[band * Q_LORA], pl.BF16, pl.Mem.Vec],  # noqa: F821
    gamma: pl.Tile[[Q_LORA], pl.BF16, pl.Mem.Vec],
    inverse_rows: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    quant_words: pl.Tile[[(band + 1) * Q_LORA // 4], pl.UINT32, pl.Mem.Vec],  # noqa: F821
    begin: pl.constexpr,
    extent: pl.constexpr,
    panel_scales: pl.Tile[[((band * (extent // 64) + 15) // 16 * 16)], pl.UINT16, pl.Mem.Vec],  # noqa: F821
    band: pl.constexpr, active: pl.Scalar[pl.INDEX],
):
    scratch = pl.create_tile([band * extent], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    # The only intra-VF read after write is the inverse or the staged tail.
    with pl.reg_scope(auto_sync=False):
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
            pl.reg.mem_bar("VST_VLD")

        quant_wide_mask = pl.reg.full_mask(lanes=256)
        magnitude_mask = pl.reg.broadcast(0x7FFF, lanes=256, dtype=pl.UINT16)
        pair_mask = pl.reg.full_mask(lanes=8)
        # Stage the tail in BF16 so normalization and FP8 packing can pipeline independently.
        if begin != 0:
            for row in pl.hardware_loop(active):
                row_inverse_scalar = pl.reg.load(inverse_rows, row, lanes=1)
                inverse_wide = pl.reg.broadcast(row_inverse_scalar, lanes=256, dtype=pl.FP32)
                for chunk in pl.hardware_loop(extent // 256):
                    column = begin + chunk * 256
                    gain = pl.reg.convert(pl.reg.load(gamma, column, lanes=256), dtype=pl.FP32)
                    value = pl.reg.convert(pl.reg.load(source, row * Q_LORA + column, lanes=256), dtype=pl.FP32)
                    normalized = pl.reg.mul(pl.reg.mul(value, inverse_wide, quant_wide_mask), gain, quant_wide_mask)
                    quant_input = pl.reg.convert(normalized, dtype=pl.BF16, rounding="R", saturate=True)
                    _norm = pl.reg.store(scratch, row * extent + chunk * 256, quant_input)
            pl.reg.mem_bar("VST_VLD")

        for row in pl.hardware_loop(active):
            if begin == 0:
                row_inverse_scalar = pl.reg.load(inverse_rows, row, lanes=1)
                inverse_wide = pl.reg.broadcast(row_inverse_scalar, lanes=256, dtype=pl.FP32)
            for chunk in pl.hardware_loop(extent // 256):
                column = begin + chunk * 256
                if begin == 0:
                    gain = pl.reg.convert(pl.reg.load(gamma, column, lanes=256), dtype=pl.FP32)
                    value = pl.reg.convert(pl.reg.load(source, row * Q_LORA + column, lanes=256), dtype=pl.FP32)
                    normalized = pl.reg.mul(pl.reg.mul(value, inverse_wide, quant_wide_mask), gain, quant_wide_mask)
                    quant_input = pl.reg.convert(normalized, dtype=pl.BF16, rounding="R", saturate=True)
                else:
                    quant_input = pl.reg.load(scratch, row * extent + chunk * 256, lanes=256)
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
def _stream_kv_transform(
    raw: pl.Tile[[band * HEAD_DIM], pl.BF16, pl.Mem.Vec],  # noqa: F821
    gain: pl.Tile[[HEAD_DIM], pl.BF16, pl.Mem.Vec],
    rope: pl.Tile[[(band + 1) * 64], pl.FP32, pl.Mem.Vec],  # noqa: F821
    output: pl.Tile[[band * 544], pl.UINT8, pl.Mem.Vec],  # noqa: F821
    band: pl.constexpr, rows: pl.Scalar[pl.INDEX],
):
    output_pairs = pl.reinterpret_view(output, pl.UINT16, shape=[band * 272])
    scratch = pl.create_tile([band * HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    # Stage each BF16 segment once, then quantize eight groups together.
    with pl.reg_scope(auto_sync=False):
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
        for row in pl.hardware_loop(rows):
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
                    if phase == 1:
                        value = pl.reg.convert(rounded, dtype=pl.FP32)
                        cosine = pl.reg.load(rope, row * 64, lanes=64)
                        sine = pl.reg.load(rope, row * 64 + 32, lanes=64)
                        even, odd = pl.reg.dintlv(value, value, full)
                        real = pl.reg.mula(pl.reg.mul(odd, pl.reg.muls(sine, -1.0, rope_mask), rope_mask), even, cosine, rope_mask)
                        imag = pl.reg.mula(pl.reg.mul(odd, cosine, rope_mask), even, sine, rope_mask)
                        rotated, _ = pl.reg.intlv(real, imag, full)
                        rounded = pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=True)
                    _norm = pl.reg.store(scratch, row * HEAD_DIM + column, rounded)
        pl.reg.mem_bar("VST_VLD")
        quant_wide_mask = pl.reg.full_mask(lanes=256)
        magnitude_mask = pl.reg.broadcast(0x7FFF, lanes=256, dtype=pl.UINT16)
        pair_mask = pl.reg.full_mask(lanes=8)
        scale_index = pl.reg.index_gen(0, lanes=4, dtype=pl.UINT16)
        four = pl.reg.full_mask(lanes=4)
        for record in pl.hardware_loop(rows):
            for half_idx in pl.hardware_loop(2):
                quant_input = pl.reg.load(scratch, record * HEAD_DIM + half_idx * 256, lanes=256)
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
                _payload = pl.reg.store(output, record * 544 + half_idx * 256, pl.reg.interpret_cast(fp8, dtype=pl.UINT8))
                packed_codes = pl.reg.interpret_cast(pl.reg.convert(exponent, dtype=pl.UINT8, saturate=False), dtype=pl.UINT16)
                _codes = pl.reg.scatter(output_pairs, scale_index, packed_codes, four, base_offset=record * 272 + HEAD_DIM // 2 + half_idx * 4)


@pl.jit.inline(auto_scope=False)
def _stream_stage_weight(
    dst0: pl.Tile[[up_n_tile, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    dst1: pl.Tile[[up_n_tile, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    dst2: pl.Tile[[up_n_tile, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    packed: pl.Tile[[lane_rows, 256], pl.UINT8, pl.Mem.Vec],  # noqa: F821
    lane: pl.Scalar[pl.INDEX], bank: pl.Scalar[pl.INDEX], lane_rows: pl.constexpr, up_n_tile: pl.constexpr,
    nz_slot: pl.constexpr, wait_slot: pl.constexpr,
):
    raw = pl.reinterpret_view(packed, pl.BF16, shape=[lane_rows * 128])
    if up_n_tile == 192:
        nz: pl.Tile[
            [lane_rows, 128], pl.BF16, pl.MemRef("nz_ring", slots=2)[nz_slot], pl.Mem.Vec,
            pl.TileView(
                blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                fractal=512, compact=pl.CompactMode.row_plus_one,
            ),
        ] = pl.tile.create([lane_rows, 128], pl.BF16, target_memory=pl.Mem.Vec)
    else:
        nz: pl.Tile[
            [lane_rows, 128], pl.BF16, pl.MemRef("nz_ring"), pl.Mem.Vec,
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
    if wait_slot:
        pl.system.wait_intra_block(pl.cast(bank + 16 * lane, pl.INT32), pipe=pl.PipeType.MTE3)
    if bank == 0:
        _sent = pl.tile.assemble(dst0, nz, [lane * lane_rows, 0])
    elif bank == 1:
        _sent = pl.tile.assemble(dst1, nz, [lane * lane_rows, 0])
    else:
        _sent = pl.tile.assemble(dst2, nz, [lane * lane_rows, 0])
    pl.system.set_intra_block(pl.cast(4 + bank + lane * 16, pl.INT32), pipe=pl.PipeType.MTE3)


@pl.jit.inline(auto_scope=False)
def _stream_stage_up_weight(
    dst0: pl.Tile[[up_n_tile, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    dst1: pl.Tile[[up_n_tile, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    dst2: pl.Tile[[up_n_tile, 128], pl.BF16, pl.Mem.Mat],  # noqa: F821
    weights: pl.Tensor, col: pl.Scalar[pl.INDEX], k: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX], bank: pl.constexpr, lane_rows: pl.constexpr, up_n_tile: pl.constexpr, wait_slot: pl.constexpr,
    query_width: pl.constexpr,
):
    weight_bytes = pl.tensor.view(weights, [query_width * Q_LORA], offsets=[UP_OFFSET])
    matrix = pl.tensor.view(weight_bytes, [query_width, Q_LORA])
    packed = pl.tile.load(
        matrix, [col + lane * lane_rows, k], [lane_rows, 256], target_memory=pl.Mem.Vec,
        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
    )
    _stream_stage_weight(dst0, dst1, dst2, packed, lane, bank, lane_rows, up_n_tile, 0, wait_slot)


@pl.jit.incore(level=pl.Level.AIC)
def _stream_qkv_cube(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, qb_payload: pl.Tensor, qb_scale: pl.Tensor,
    down: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, down_n_tile: pl.constexpr, up_n_tile: pl.constexpr,
    query_width: pl.constexpr,
    up_banks: pl.constexpr,
):
    """Run both GEMMs and order the intermediate GM buffers with events."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    cube = pl.tile.get_block_idx()
    cores = pl.tile.get_block_num()
    scale_bytes = pl.tensor.view(weights, [QKV_WIDTH * (D // 32)], offsets=[DOWN_SCALE_OFFSET])
    # Two bytes per scale pair preserve the packed GM layout in the NZ load.
    wkv_scale = pl.tensor.view(scale_bytes, [D // 64, 2 * QKV_WIDTH])
    columns = QKV_WIDTH // down_n_tile
    valid_m = pl.tensor.dim(query, 0)
    tasks = ((valid_m + down_m_tile - 1) // down_m_tile) * columns
    down_bytes = pl.tensor.view(weights, [QKV_WIDTH * D], offsets=[0])
    matrix = pl.tensor.view(down_bytes, [QKV_WIDTH, D])
    for buf in pl.unroll(6):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, buf, core_type=pl.KernelType.AIC)
    for slot in pl.unroll(2):
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    for task in pl.range(cube, tasks, cores):
        row = task // columns * down_m_tile
        active_rows = pl.min(down_m_tile, valid_m - row)
        col = task % columns * down_n_tile
        if task == cube or cores % columns != 0:
            if task != cube:
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6, core_type=pl.KernelType.AIC)
            _first: pl.Tile[
                [down_n_tile, 512], pl.UINT8, pl.MemRef("q_payload", slots=Q_PANELS)[4], pl.Mem.Mat,
            ] = pl.load(matrix, [col, 0], [down_n_tile, 512], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
            if up_banks == 3:
                for panel in pl.unroll(2):
                    _first_tail: pl.Tile[
                        [down_n_tile, 256], pl.UINT8, pl.MemRef("A0_weight_ring", slots=up_banks)[1 + panel], pl.Mem.Mat,
                    ] = pl.load(matrix, [col, 512 + panel * 256], [down_n_tile, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
            else:
                _first_tail: pl.Tile[
                    [down_n_tile, 512], pl.UINT8, pl.MemRef("A0_weight_ring", slots=up_banks)[1], pl.Mem.Mat,
                ] = pl.load(matrix, [col, 512], [down_n_tile, 512], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
        down_m = active_rows
        down_seed = pl.tile.create([down_m_tile, down_n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
        down_acc = pl.set_validshape(down_seed, down_m, down_n_tile)
        for pair_id in pl.range(3):
            for scale_bank in pl.unroll(2):
                cycle = pair_id * 2 + scale_bank
                if cycle < 5:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                    k = cycle * 1024 + 0 * 512
                    _payload: pl.Tile[
                        [down_m_tile, 512], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[0], pl.Mem.Mat,
                    ] = pl.load(payload, [row, k], [down_m_tile, 512], valid_shape=[active_rows, 512], target_memory=pl.Mem.Mat)
                    if cycle > 0:
                        _raw: pl.Tile[
                            [down_n_tile, 512], pl.UINT8, pl.MemRef("q_payload", slots=Q_PANELS)[2 + 0], pl.Mem.Mat,
                        ] = pl.load(matrix, [col, k], [down_n_tile, 512], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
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
                        if bank == 2:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                            k = cycle * 1024 + 1 * 512
                            _payload: pl.Tile[
                                [down_m_tile, 512], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[1], pl.Mem.Mat,
                            ] = pl.load(payload, [row, k], [down_m_tile, 512], valid_shape=[active_rows, 512], target_memory=pl.Mem.Mat)
                            if cycle > 0:
                                _raw: pl.Tile[
                                    [down_n_tile, 512], pl.UINT8, pl.MemRef("q_payload", slots=Q_PANELS)[2 + 1], pl.Mem.Mat,
                                ] = pl.load(matrix, [col, k], [down_n_tile, 512], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                        if bank % 2 == 0:
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank // 2, core_type=pl.KernelType.AIC)
                        a: pl.Tile[
                            [down_m_tile, 512], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[bank // 2], pl.Mem.Mat,
                        ] = pl.tile.create([down_m_tile, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        weight_pair: pl.Tile[
                            [down_n_tile, 512], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[2 + bank // 2], pl.Mem.Mat,
                        ] = pl.tile.create([down_n_tile, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        slot = bank % 2
                        k_group = bank * (256 // 32)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                        down_src = pl.set_validshape(a, (down_m + 15) // 16 * 16, 512)
                        down_packet: pl.Tile[
                            [down_m_tile, DOWN_K_TILE], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[slot], pl.Mem.Left,
                        ] = pl.tile.extract(down_src, 0, (bank % 2) * 256, [down_m_tile, DOWN_K_TILE], target_memory=pl.Mem.Left)
                        down_lhs = pl.set_validshape(down_packet, down_m, DOWN_K_TILE)
                        if cycle == 0:
                            if bank < 2:
                                first: pl.Tile[
                                    [down_n_tile, 512], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[4], pl.Mem.Mat,
                                ] = pl.tile.create([down_n_tile, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                right: pl.Tile[[256, down_n_tile], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[slot], pl.Mem.Right] = pl.tile.extract(pl.tile.transpose_view(first), (bank % 2) * 256, 0, [256, down_n_tile], target_memory=pl.Mem.Right)
                            else:
                                if up_banks == 3:
                                    last: pl.Tile[
                                        [down_n_tile, 256], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=up_banks)[1 + bank % 2], pl.Mem.Mat,
                                    ] = pl.tile.create([down_n_tile, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                    right: pl.Tile[[256, down_n_tile], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[slot], pl.Mem.Right] = pl.tile.extract(pl.tile.transpose_view(last), 0, 0, [256, down_n_tile], target_memory=pl.Mem.Right)
                                else:
                                    last: pl.Tile[
                                        [down_n_tile, 512], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=up_banks)[1], pl.Mem.Mat,
                                    ] = pl.tile.create([down_n_tile, 512], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                    right: pl.Tile[[256, down_n_tile], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[slot], pl.Mem.Right] = pl.tile.extract(pl.tile.transpose_view(last), (bank % 2) * 256, 0, [256, down_n_tile], target_memory=pl.Mem.Right)
                        else:
                            right: pl.Tile[[256, down_n_tile], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[slot], pl.Mem.Right] = pl.tile.extract(pl.tile.transpose_view(weight_pair), (bank % 2) * 256, 0, [256, down_n_tile], target_memory=pl.Mem.Right)
                        if bank == 0:
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4 + scale_bank, core_type=pl.KernelType.AIC)
                        # A5 derives the MX scale address from the payload address divided by 16.
                        left_scale: pl.Tile[[down_m_tile, 256 // 32], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2 * slot], pl.Mem.LeftScale] = pl.tile.extract(full_sa, 0, k_group, [down_m_tile, 256 // 32], target_memory=pl.Mem.LeftScale)
                        right_scale: pl.Tile[[256 // 32, down_n_tile], pl.FP8E8M0, pl.MemRef("kv_decode_right_scale", slots=3)[2 * slot], pl.Mem.RightScale] = pl.tile.extract(full_sb, k_group, 0, [256 // 32, down_n_tile], target_memory=pl.Mem.RightScale)
                        if bank == 3:
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + scale_bank, core_type=pl.KernelType.AIC)
                        if bank % 2 == 1:
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank // 2, core_type=pl.KernelType.AIC)
                        if bank == 3 and cycle == 0 and task + cores >= tasks:
                            # Release the shared L1 slots after the final Down read.
                            for lane in pl.unroll(2):
                                pl.system.set_intra_block(pl.cast(1 + lane * 16, pl.INT32), pipe=pl.PipeType.MTE1)
                                if up_banks == 3:
                                    pl.system.set_intra_block(pl.cast(2 + lane * 16, pl.INT32), pipe=pl.PipeType.MTE1)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, slot, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, slot, core_type=pl.KernelType.AIC)
                        if bank == 0 and cycle == 0:
                            down_acc = pl.matmul_mx(down_lhs, left_scale, right, right_scale, acc_phase=pl.AccPhase.Partial)
                        elif bank == 3 and cycle == 4:
                            down_acc = pl.matmul_mx_acc(
                                down_acc, down_lhs, left_scale, right, right_scale, acc_phase=pl.AccPhase.Final,
                            )
                            down = pl.store(down_acc, [row, col], down, st_phase=pl.STPhase.Final)
                        else:
                            down_acc = pl.matmul_mx_acc(
                                down_acc, down_lhs, left_scale, right, right_scale, acc_phase=pl.AccPhase.Partial,
                            )
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    for slot in pl.unroll(2):
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    for buf in pl.unroll(6):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, buf, core_type=pl.KernelType.AIC)
    pl.system.sync_set(0, pipe=pl.PipeType.FIX, ffts_mode=0)
    pl.system.sync_wait(0, pipe=pl.PipeType.FIX)
    pl.system.set_intra_block(DOWN_DONE, pipe=pl.PipeType.FIX)
    pl.system.set_intra_block(DOWN_DONE + 16, pipe=pl.PipeType.FIX)
    if cube >= tasks:
        for lane in pl.unroll(2):
            pl.system.set_intra_block(pl.cast(1 + lane * 16, pl.INT32), pipe=pl.PipeType.MTE1)
            if up_banks == 3:
                pl.system.set_intra_block(pl.cast(2 + lane * 16, pl.INT32), pipe=pl.PipeType.MTE1)
    blocks = (valid_m + rows - 1) // rows
    per_core = (query_width // up_n_tile + cores - 1 - cube) // cores
    for slot in pl.unroll(2):
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    for tile in pl.range(blocks):
        if tile > 0:
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
        prior = tile * per_core
        origin = tile * rows
        store_rows = pl.min(rows, pl.tensor.dim(query, 0) - origin)
        # TEXTRACT lays out a full physical M in L0A. MAD must use that
        # same pitch for every K panel, including partially filled tiles.
        # A phased store must consume the final MAD result directly. Use an
        # explicit M/FIX handoff when the store needs a narrower valid shape.
        up_scale_offset = UP_OFFSET + query_width * Q_LORA
        up_scale_bytes = pl.tensor.view(weights, [query_width * (Q_LORA // 32)], offsets=[up_scale_offset])
        up_wkv_scale = pl.tensor.view(up_scale_bytes, [Q_LORA // 64, 2 * query_width])
        # Down has retired. Reuse its scale area and allocate alternating Up B scales.
        first_packed_b: pl.Tile[
            [32, 2 * up_n_tile], pl.UINT8, pl.MemRef("A1_down_ring", slots=2)[0], pl.Mem.Mat,
        ] = pl.load(
            up_wkv_scale, [0, 2 * cube * up_n_tile], [32, 2 * up_n_tile],
            valid_shape=[Q_LORA // 64, 2 * up_n_tile], target_memory=pl.Mem.Mat,
        )
        if tile == 0:
            pl.system.wait_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.FIX)
            pl.system.sync_set(1, pipe=pl.PipeType.FIX, ffts_mode=0)
            pl.system.wait_intra_block(QUERY_TILE_READY, pipe=pl.PipeType.FIX)
            pl.system.sync_set(2, pipe=pl.PipeType.FIX, ffts_mode=0)
            pl.system.wait_intra_block(QUERY_READY, pipe=pl.PipeType.FIX)
            pl.system.sync_set(3, pipe=pl.PipeType.FIX, ffts_mode=0)
            pl.system.sync_wait(1, pipe=pl.PipeType.MTE2)
        up_panel_k = 2 * UP_K_TILE
        # Each Query panel is already NZ in GM. Copy its contiguous bytes into L1.
        panel_grid = pl.tensor.view(qb_payload, [pl.tensor.dim(qb_payload, 0) // rows * Q_PANELS, rows * FIRST_K])
        activation_bytes = pl.tensor.view(panel_grid, [Q_PANELS, rows * FIRST_K], offsets=[tile * Q_PANELS, 0])
        small_grid = pl.tensor.view(qb_payload, [blocks * Q_PANELS * (rows // 16), 16 * FIRST_K])
        if tile == 0:
            if store_rows <= 16:
                _first_query_short: pl.Tile[
                    [1, 16 * FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[0], pl.Mem.Mat,
                ] = pl.load(small_grid, [tile * Q_PANELS * (rows // 16) + 0, 0], [1, 16 * FIRST_K], target_memory=pl.Mem.Mat)
            else:
                _first_query: pl.Tile[
                    [1, rows * FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[0], pl.Mem.Mat,
                ] = pl.load(activation_bytes, [0, 0], [1, rows * FIRST_K], target_memory=pl.Mem.Mat)
        # MTE2 can run ahead of MTE1. Reserve one event per Q panel, then two for scales.
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
        activation_scale_bytes = pl.tensor.view(qb_scale, [rows * (Q_LORA // 32)], offsets=[origin * (Q_LORA // 32)])
        first_scale_bytes = pl.tensor.view(activation_scale_bytes, [rows * (FIRST_K // 32)], offsets=[0])
        tail_scale_bytes = pl.tensor.view(
            activation_scale_bytes, [rows * ((Q_LORA - FIRST_K) // 32)], offsets=[rows * (FIRST_K // 32)],
        )
        first_scale_gm = pl.tensor.view(first_scale_bytes, [FIRST_K // 32, rows], layout=pl.MX_B_DN)
        tail_scale_gm = pl.tensor.view(tail_scale_bytes, [(Q_LORA - FIRST_K) // 32, rows], layout=pl.MX_B_DN)
        if tile == 0:
            _initial_scale_load: pl.Tile[
                [FIRST_K // 32, rows], pl.FP8E8M0,
                pl.MemRef("down_scale_a", slots=2)[0], pl.Mem.Mat,
            ] = pl.load(first_scale_gm, [0, 0], [FIRST_K // 32, rows], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
        _first_scale_load: pl.Tile[
            [FIRST_K // 32, rows], pl.FP8E8M0,
            pl.MemRef("down_scale_a", slots=2)[0], pl.Mem.Mat,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
        ] = pl.tile.create([FIRST_K // 32, rows], pl.FP8E8M0, target_memory=pl.Mem.Mat)
        first_scales = pl.tile.transpose_view(_first_scale_load)
        tail_nn: pl.Tile[
            [(Q_LORA - FIRST_K) // 32, rows], pl.FP8E8M0,
            pl.Mem.Mat,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
        ] = pl.tile.create([(Q_LORA - FIRST_K) // 32, rows], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
        # The V2C packet may be ready before the GM loads of Q and its scale.
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, Q_PANELS, core_type=pl.KernelType.AIC)
        up_tasks = query_width // up_n_tile
        for up_task in pl.range(cube, up_tasks, cores):
            up_row = origin
            up_col = up_task * up_n_tile
            sf_bank = (up_task // cores) % 2
            # B-scale uses events 5 and 7. The remaining A-scale panel uses event 6.
            sf_ready = Q_PANELS + 2 * sf_bank
            if up_task >= 2 * cores:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6 + sf_bank, core_type=pl.KernelType.AIC)
            if up_task != cube:
                _packed_full: pl.Tile[
                    [32, 2 * up_n_tile], pl.UINT8, pl.MemRef("A1_down_ring", slots=2)[sf_bank], pl.Mem.Mat,
                ] = pl.load(
                    up_wkv_scale, [0, 2 * up_col], [32, 2 * up_n_tile],
                    valid_shape=[Q_LORA // 64, 2 * up_n_tile], target_memory=pl.Mem.Mat,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, sf_ready, core_type=pl.KernelType.AIC)
            up_full_sb: pl.Tile[
                [(Q_LORA + 1023) // 1024 * 32, up_n_tile], pl.FP8E8M0, pl.MemRef("A1_down_ring", slots=2)[sf_bank], pl.Mem.Mat,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32),
            ] = pl.tile.create([(Q_LORA + 1023) // 1024 * 32, up_n_tile], dtype=pl.FP8E8M0, target_memory=pl.Mem.Mat)
            mad_m0 = pl.min(128, store_rows)
            mad_m1 = pl.max(1, store_rows - 128)
            seed0 = pl.tile.create([128, up_n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
            up_acc0 = pl.set_validshape(seed0, mad_m0, up_n_tile)
            seed1 = pl.tile.create([128, up_n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
            up_acc1 = pl.set_validshape(seed1, mad_m1, up_n_tile)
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
                            if step == 1 and tile == 0:
                                # Every AIV0 must finish publishing the tail before either GM read.
                                pl.system.sync_wait(2, pipe=pl.PipeType.MTE2)
                            if store_rows <= 16:
                                _loaded_activation_short: pl.Tile[
                                    [1, 16 * FIRST_K], pl.FP8E4M3FN,
                                    pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                                ] = pl.load(
                                    small_grid, [tile * Q_PANELS * (rows // 16) + step, 0], [1, 16 * FIRST_K],
                                    target_memory=pl.Mem.Mat,
                                )
                            else:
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
                    panel = ((prior + up_task // cores) * Q_PANELS + step) % up_banks
                    selected: pl.Tile[
                        [up_n_tile, 256], pl.FP8E4M3FN, pl.MemRef("A0_weight_ring", slots=up_banks)[panel], pl.Mem.Mat,
                    ] = pl.tile.create([up_n_tile, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                    right_panel = pl.tile.transpose_view(selected)
                    pl.system.wait_intra_block(pl.cast(4 + panel, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.wait_intra_block(pl.cast(4 + panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    if up_task == cube:
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, step, core_type=pl.KernelType.AIC)
                    tail_scales = pl.tile.transpose_view(tail_nn)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    if store_rows <= 16:
                        small_src0: pl.Tile[
                            [16, FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                        ] = pl.tile.create([16, FIRST_K], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        _short_left0: pl.Tile[
                            [16, 128], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[0], pl.Mem.Left,
                        ] = pl.tile.extract(small_src0, 0, 0, [16, 128], target_memory=pl.Mem.Left)
                    else:
                        act0: pl.Tile[
                            [rows, FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                        ] = pl.tile.create([rows, FIRST_K], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        packed00 = pl.set_validshape(act0, 0 + (mad_m0 + 15) // 16 * 16, FIRST_K)
                        _full_left0: pl.Tile[[128,128], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(
                            packed00, 0, 0, [128,128], target_memory=pl.Mem.Left,
                        )
                    left00: pl.Tile[
                        [128, 128], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[0], pl.Mem.Left,
                    ] = pl.tile.create([128, 128], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
                    lhs00 = pl.set_validshape(left00, mad_m0, 128)
                    rhs0: pl.Tile[[128,up_n_tile], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                        right_panel, 0, 0, [128,up_n_tile], target_memory=pl.Mem.Right,
                    )
                    if phase == 0:
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, sf_ready, core_type=pl.KernelType.AIC)
                    elif up_task == cube and step == 1:
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, Q_PANELS + 1, core_type=pl.KernelType.AIC)
                    if phase == 0:
                        sa00: pl.Tile[[128,4], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[0], pl.Mem.LeftScale] = pl.tile.extract(
                            first_scales, 0, 0, [128,4], target_memory=pl.Mem.LeftScale,
                        )
                    else:
                        sa00: pl.Tile[[128,4], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[0], pl.Mem.LeftScale] = pl.tile.extract(
                            tail_scales, 0, (k_base + 0 - FIRST_K) // 32, [128,4], target_memory=pl.Mem.LeftScale,
                        )
                    sb0: pl.Tile[[4,up_n_tile], pl.FP8E8M0, pl.MemRef("kv_decode_right_scale", slots=3)[0], pl.Mem.RightScale] = pl.tile.extract(
                        up_full_sb, (k_base + 0) // 32, 0, [4,up_n_tile], target_memory=pl.Mem.RightScale,
                    )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    if phase == 0:
                        up_acc0 = pl.matmul_mx(lhs00, sa00, rhs0, sb0, acc_phase=pl.AccPhase.Partial)
                    else:
                        up_acc0 = pl.matmul_mx_acc(up_acc0, lhs00, sa00, rhs0, sb0, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if store_rows <= 16:
                        small_src1: pl.Tile[
                            [16, FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                        ] = pl.tile.create([16, FIRST_K], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        _short_left1: pl.Tile[
                            [16, 128], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[1], pl.Mem.Left,
                        ] = pl.tile.extract(small_src1, 0, 128, [16, 128], target_memory=pl.Mem.Left)
                    else:
                        act1: pl.Tile[
                            [rows, FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                        ] = pl.tile.create([rows, FIRST_K], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        packed01 = pl.set_validshape(act1, 0 + (mad_m0 + 15) // 16 * 16, FIRST_K)
                        _full_left1: pl.Tile[[128,128], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(
                            packed01, 0, 128, [128,128], target_memory=pl.Mem.Left,
                        )
                    left01: pl.Tile[
                        [128, 128], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[1], pl.Mem.Left,
                    ] = pl.tile.create([128, 128], pl.FP8E4M3FN, target_memory=pl.Mem.Left)
                    lhs01 = pl.set_validshape(left01, mad_m0, 128)
                    rhs1: pl.Tile[[128,up_n_tile], pl.FP8E4M3FN, pl.MemRef("right_l0_ring", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                        right_panel, 128, 0, [128,up_n_tile], target_memory=pl.Mem.Right,
                    )
                    if phase == 0:
                        sa01: pl.Tile[[128,4], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2], pl.Mem.LeftScale] = pl.tile.extract(
                            first_scales, 0, 4, [128,4], target_memory=pl.Mem.LeftScale,
                        )
                    else:
                        sa01: pl.Tile[[128,4], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2], pl.Mem.LeftScale] = pl.tile.extract(
                            tail_scales, 0, (k_base + 128 - FIRST_K) // 32, [128,4], target_memory=pl.Mem.LeftScale,
                        )
                    sb1: pl.Tile[[4,up_n_tile], pl.FP8E8M0, pl.MemRef("kv_decode_right_scale", slots=3)[2], pl.Mem.RightScale] = pl.tile.extract(
                        up_full_sb, (k_base + 128) // 32, 0, [4,up_n_tile], target_memory=pl.Mem.RightScale,
                    )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    if phase == 2:
                        if valid_m <= rows + 16:
                            up_acc0 = pl.matmul_mx_acc(up_acc0, lhs01, sa01, rhs1, sb1, acc_phase=pl.AccPhase.Final)
                            query = pl.store(up_acc0, [up_row + 0, up_col], query, st_phase=pl.STPhase.Final)
                        else:
                            up_acc0 = pl.matmul_mx_acc(up_acc0, lhs01, sa01, rhs1, sb1, acc_phase=pl.AccPhase.Final)
                            query = pl.store(up_acc0, [up_row + 0, up_col], query, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                    else:
                        up_acc0 = pl.matmul_mx_acc(up_acc0, lhs01, sa01, rhs1, sb1, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    if store_rows > 128:
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                        act2: pl.Tile[
                            [rows, FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[step], pl.Mem.Mat,
                        ] = pl.tile.create([rows, FIRST_K], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        packed10 = pl.set_validshape(act2, 128 + (mad_m1 + 15) // 16 * 16, FIRST_K)
                        left10: pl.Tile[[128,128], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(
                            packed10, 128, 0, [128,128], target_memory=pl.Mem.Left,
                        )
                        lhs10 = pl.set_validshape(left10, mad_m1, 128)
                        if phase == 0:
                            sa10: pl.Tile[[128,4], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[0], pl.Mem.LeftScale] = pl.tile.extract(
                                first_scales, 128, 0, [128,4], target_memory=pl.Mem.LeftScale,
                            )
                        else:
                            sa10: pl.Tile[[128,4], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[0], pl.Mem.LeftScale] = pl.tile.extract(
                                tail_scales, 128, (k_base + 0 - FIRST_K) // 32, [128,4], target_memory=pl.Mem.LeftScale,
                            )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        if phase == 0:
                            up_acc1 = pl.matmul_mx(lhs10, sa10, rhs0, sb0, acc_phase=pl.AccPhase.Partial)
                        else:
                            up_acc1 = pl.matmul_mx_acc(up_acc1, lhs10, sa10, rhs0, sb0, acc_phase=pl.AccPhase.Partial)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                        packed11 = pl.set_validshape(act2, 128 + (mad_m1 + 15) // 16 * 16, FIRST_K)
                        left11: pl.Tile[[128,128], pl.FP8E4M3FN, pl.MemRef("up_payload_a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(
                            packed11, 128, 128, [128,128], target_memory=pl.Mem.Left,
                        )
                        lhs11 = pl.set_validshape(left11, mad_m1, 128)
                        if phase == 0:
                            sa11: pl.Tile[[128,4], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2], pl.Mem.LeftScale] = pl.tile.extract(
                                first_scales, 128, 4, [128,4], target_memory=pl.Mem.LeftScale,
                            )
                        else:
                            sa11: pl.Tile[[128,4], pl.FP8E8M0, pl.MemRef("kv_decode_left_scale", slots=3)[2], pl.Mem.LeftScale] = pl.tile.extract(
                                tail_scales, 128, (k_base + 128 - FIRST_K) // 32, [128,4], target_memory=pl.Mem.LeftScale,
                            )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                        if phase == 2:
                            if valid_m <= rows + 16:
                                up_acc1 = pl.matmul_mx_acc(up_acc1, lhs11, sa11, rhs1, sb1, acc_phase=pl.AccPhase.Final)
                                query = pl.store(up_acc1, [up_row + 128, up_col], query, st_phase=pl.STPhase.Final)
                            else:
                                up_acc1 = pl.matmul_mx_acc(up_acc1, lhs11, sa11, rhs1, sb1, acc_phase=pl.AccPhase.Final)
                                query = pl.store(up_acc1, [up_row + 128, up_col], query, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                        else:
                            up_acc1 = pl.matmul_mx_acc(up_acc1, lhs11, sa11, rhs1, sb1, acc_phase=pl.AccPhase.Partial)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    pl.system.set_intra_block(pl.cast(panel, pl.INT32), pipe=pl.PipeType.MTE1)
                    pl.system.set_intra_block(pl.cast(panel + 16, pl.INT32), pipe=pl.PipeType.MTE1)
                    if phase == 0:
                        if tile + 1 < blocks and up_task + cores >= up_tasks:
                            if tile == 0:
                                pl.system.sync_wait(3, pipe=pl.PipeType.MTE2)
                            # The final N wave has finished both reads of panel zero.
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                            next_origin = (tile + 1) * rows
                            next_bytes = pl.tensor.view(panel_grid, [Q_PANELS, rows * FIRST_K], offsets=[(tile + 1) * Q_PANELS, 0])
                            next_scale_bytes = pl.tensor.view(
                                qb_scale, [rows * (FIRST_K // 32)], offsets=[next_origin * (Q_LORA // 32)],
                            )
                            next_scale_gm = pl.tensor.view(next_scale_bytes, [FIRST_K // 32, rows], layout=pl.MX_B_DN)
                            if valid_m - next_origin <= 16:
                                _next_query_short: pl.Tile[
                                    [1, 16 * FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[0], pl.Mem.Mat,
                                ] = pl.load(small_grid, [(tile + 1) * Q_PANELS * (rows // 16) + 0, 0], [1, 16 * FIRST_K], target_memory=pl.Mem.Mat)
                            else:
                                _next_query: pl.Tile[
                                    [1, rows * FIRST_K], pl.FP8E4M3FN, pl.MemRef("q_payload", slots=Q_PANELS)[0], pl.Mem.Mat,
                                ] = pl.load(next_bytes, [0, 0], [1, rows * FIRST_K], target_memory=pl.Mem.Mat)
                            _next_scale_load: pl.Tile[
                                [FIRST_K // 32, rows], pl.FP8E8M0,
                                pl.MemRef("down_scale_a", slots=2)[0], pl.Mem.Mat,
                            ] = pl.load(next_scale_gm, [0, 0], [FIRST_K // 32, rows], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
            if up_task + 2 * cores < up_tasks:
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 6 + sf_bank, core_type=pl.KernelType.AIC)
        if tile + 1 < blocks:
            # Protect shared Q panels and scales across M tiles without draining FIX.
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    if blocks == 1:
        pl.system.sync_wait(3, pipe=pl.PipeType.MTE2)
    for slot in pl.unroll(2):
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return down, query


@pl.jit.incore(level=pl.Level.AIV)
def _stream_qkv_vector(
    down: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor], qb_payload: pl.Out[pl.Tensor], qb_scale: pl.Out[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, down_n_tile: pl.constexpr, up_n_tile: pl.constexpr,
    query_width: pl.constexpr, band: pl.constexpr,
    up_banks: pl.constexpr,
):
    """Publish Q-B's operands before parallel KV normalization and packing."""
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE})
    subblock = pl.tile.get_subblock_idx()
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    weight0: pl.Tile[
        [up_n_tile, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=up_banks)[0], pl.Mem.Mat,
    ] = pl.tile.create([up_n_tile, 128], pl.BF16, target_memory=pl.Mem.Mat)
    weight1: pl.Tile[
        [up_n_tile, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=up_banks)[1], pl.Mem.Mat,
    ] = pl.tile.create([up_n_tile, 128], pl.BF16, target_memory=pl.Mem.Mat)
    if up_banks == 3:
        weight2: pl.Tile[
            [up_n_tile, 128], pl.BF16, pl.MemRef("A0_weight_ring", slots=up_banks)[2], pl.Mem.Mat,
        ] = pl.tile.create([up_n_tile, 128], pl.BF16, target_memory=pl.Mem.Mat)
    else:
        weight2 = weight1
    up_tasks = query_width // up_n_tile
    _stream_stage_up_weight(weight0, weight1, weight2, weights, block * up_n_tile, 0, subblock, 0, up_n_tile // 2, up_n_tile, False, query_width)
    # Stage the next weight before the Q and KV epilogues.
    _stream_stage_up_weight(weight0, weight1, weight2, weights, block * up_n_tile, FIRST_K, subblock, 1, up_n_tile // 2, up_n_tile, True, query_width)
    if up_banks == 3:
        _stream_stage_up_weight(weight0, weight1, weight2, weights, block * up_n_tile, 2 * FIRST_K, subblock, 2, up_n_tile // 2, up_n_tile, True, query_width)
    up_bytes = pl.tensor.view(weights, [query_width * Q_LORA], offsets=[UP_OFFSET])
    up_matrix = pl.tensor.view(up_bytes, [query_width, Q_LORA])
    tiles = pl.tensor.dim(qb_payload, 0) // rows
    scale_row = pl.tensor.view(qb_scale, [1, pl.tensor.dim(qb_scale, 0)])
    chunks = (pl.tensor.dim(slots, 0) + band - 1) // band
    down_event = pl.cast(DOWN_DONE + 16 * subblock, pl.INT32)
    if subblock == 0:
        gamma_offset = UP_OFFSET + query_width * (Q_LORA + Q_LORA // 32)
        if block < chunks:
            xf_gamma_bytes = pl.tensor.view(weights, [2 * Q_LORA], offsets=[gamma_offset])
            xf_gamma_raw = pl.load(xf_gamma_bytes, [0], [2 * Q_LORA], target_memory=pl.Mem.Vec)
            xf_gamma = pl.tile.reinterpret_view(xf_gamma_raw, pl.BF16)
            pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
            for chunk in pl.range(block, chunks, workers):
                xf_row = chunk * band
                active = pl.min(band, pl.tensor.dim(slots, 0) - xf_row)
                xf_source = pl.load(down, [xf_row, 0], [band, Q_LORA], target_memory=pl.Mem.Vec)
                xf_inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                xf_words = pl.create_tile([(band + 1) * Q_LORA // 4], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
                flat_source = pl.reshape(xf_source, [band * Q_LORA])
                payload_bytes = pl.reinterpret_view(xf_words, pl.INT8, shape=[Q_LORA // 32, (band + 1) * 32])
                xf_packed = pl.reinterpret_view(payload_bytes, pl.FP8E4M3FN)
                small_payload = pl.tensor.view(qb_payload, [tiles * (Q_LORA // 32) * (rows // 16), 16 * 32])
                payload_grid = pl.tensor.view(qb_payload, [tiles * (Q_LORA // 32), rows * 32])
                panel_base = xf_row // rows * (Q_LORA // 32)
                local_row = xf_row % rows
                scale_base = panel_base * rows
                first_scales = pl.create_tile([((band + 3) // 4 * 16)], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
                _stream_q_transform_panel(flat_source, xf_gamma, xf_inverse, xf_words, 0, FIRST_K, first_scales, band, active)
                panel_payload = pl.tile.slice(
                    xf_packed, [FIRST_K // 32, (band + 1) * 32], [0 // 32, 0],
                    valid_shape=[FIRST_K // 32, active * 32],
                )
                if pl.tensor.dim(slots, 0) - xf_row // rows * rows <= 16:
                    _short_payload = pl.store(panel_payload, [panel_base * (rows // 16), local_row * 32], small_payload)
                else:
                    _payload = pl.store(panel_payload, [panel_base, local_row * 32], payload_grid)
                scale_bytes = pl.reinterpret_view(first_scales, pl.UINT8, shape=[1, (band + 3) // 4 * 32])
                xf_codes = pl.reinterpret_view(scale_bytes, pl.FP8E8M0)
                first_codes = pl.set_validshape(xf_codes, 1, active * (FIRST_K // 32))
                _scales = pl.store(first_codes, [0, scale_base + local_row * (FIRST_K // 32)], scale_row)
                # With full occupancy, the first wave covers the complete first M tile.
                # Later tiles are ordered by QUERY_READY and the step-1 global wait.
                if (workers == QKV_CLUSTERS and chunk == block) or (workers != QKV_CLUSTERS and chunk + workers >= chunks):
                    pl.system.set_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.MTE3)
                tail_scales = pl.create_tile([band * ((Q_LORA - FIRST_K) // 64)], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
                _stream_q_transform_panel(flat_source, xf_gamma, xf_inverse, xf_words, FIRST_K, Q_LORA - FIRST_K, tail_scales, band, active)
                panel_payload = pl.tile.slice(
                    xf_packed, [(Q_LORA - FIRST_K) // 32, (band + 1) * 32], [FIRST_K // 32, 0],
                    valid_shape=[(Q_LORA - FIRST_K) // 32, active * 32],
                )
                if pl.tensor.dim(slots, 0) - xf_row // rows * rows <= 16:
                    _short_payload = pl.store(panel_payload, [panel_base * (rows // 16) + FIRST_K // 32, local_row * 32], small_payload)
                else:
                    _payload = pl.store(panel_payload, [panel_base + FIRST_K // 32, local_row * 32], payload_grid)
                scale_bytes = pl.reinterpret_view(tail_scales, pl.UINT8, shape=[1, band * ((Q_LORA - FIRST_K) // 32)])
                xf_codes = pl.reinterpret_view(scale_bytes, pl.FP8E8M0)
                tail_codes = pl.set_validshape(xf_codes, 1, active * ((Q_LORA - FIRST_K) // 32))
                tail_offset = scale_base + FIRST_K * rows // 32 + local_row * ((Q_LORA - FIRST_K) // 32)
                _scales = pl.store(tail_codes, [0, tail_offset], scale_row)
                if (workers == QKV_CLUSTERS and chunk == block) or (workers != QKV_CLUSTERS and chunk + workers >= chunks):
                    pl.system.set_intra_block(QUERY_TILE_READY, pipe=pl.PipeType.MTE3)
        else:
            pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
            pl.system.set_intra_block(QUERY_FIRST_READY, pipe=pl.PipeType.MTE3)
            pl.system.set_intra_block(QUERY_TILE_READY, pipe=pl.PipeType.MTE3)
        pl.system.set_intra_block(QUERY_READY, pipe=pl.PipeType.MTE3)
    else:
        gain = pl.load(kv_norm, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
        logical_rows = pl.tensor.dim(slots, 0)
        slot_count = pl.tensor.dim(cache, 0) * WINDOW_PAGE_SIZE
        cache_flat = pl.tensor.view(cache, [slot_count, WINDOW_CACHE_BYTES])
        if block >= chunks:
            pl.system.wait_intra_block(down_event, pipe=pl.PipeType.MTE2)
        for xf_chunk in pl.range(block, chunks, workers):
            xf_row = xf_chunk * band
            kv_live = pl.min(band, logical_rows - xf_row)
            xf_rope = pl.tile.create([band + 1, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            for xf_index in pl.range(kv_live):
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
            xf_raw = pl.reshape(xf_kv, [band * HEAD_DIM])
            rope_flat = pl.reshape(xf_rope, [(band + 1) * 64])
            xf_output = pl.create_tile([band * 544], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
            _stream_kv_transform(xf_raw, gain, rope_flat, xf_output, band, kv_live)
            output_rows = pl.reshape(xf_output, [band, 544])
            for xf_index in pl.range(kv_live):
                xf_slot = slot_count
                if xf_row + xf_index < logical_rows:
                    xf_slot = pl.cast(pl.read(slots, [xf_row + xf_index]), pl.INDEX)
                if xf_slot >= 0 and xf_slot < slot_count:
                    xf_entry = pl.tile.slice(output_rows, [1, 544], [xf_index, 0], valid_shape=[1, WINDOW_CACHE_BYTES])
                    _stored = pl.store(xf_entry, [xf_slot, 0], cache_flat)
    # Keep both raw loads ahead of the waits for free L1 banks.
    per_core = (up_tasks + workers - 1 - block) // workers
    packets = tiles * per_core * Q_PANELS
    half = up_n_tile // 2
    if up_banks == 3:
        _stream_stage_up_weight(weight0, weight1, weight2, weights, block * up_n_tile, 3 * FIRST_K, subblock, 0, up_n_tile // 2, up_n_tile, True, query_width)
    for pair in pl.range(up_banks - 1, packets // 2):
        idx0 = 2 * pair
        idx1 = idx0 + 1
        wave0 = idx0 // Q_PANELS % per_core
        wave1 = idx1 // Q_PANELS % per_core
        even = pl.tile.load(
            up_matrix, [(wave0 * workers + block) * up_n_tile + subblock * half, idx0 % Q_PANELS * FIRST_K],
            [up_n_tile // 2, FIRST_K], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
        )
        odd = pl.tile.load(
            up_matrix, [(wave1 * workers + block) * up_n_tile + subblock * half, idx1 % Q_PANELS * FIRST_K],
            [up_n_tile // 2, FIRST_K], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
        )
        _stream_stage_weight(weight0, weight1, weight2, even, subblock, idx0 % up_banks, up_n_tile // 2, up_n_tile, 0, True)
        _stream_stage_weight(weight0, weight1, weight2, odd, subblock, idx1 % up_banks, up_n_tile // 2, up_n_tile, 1, True)
    if packets % 2 != 0:
        last_packet = pl.tile.load(
            up_matrix, [((per_core - 1) * workers + block) * up_n_tile + subblock * half, (Q_PANELS - 1) * FIRST_K],
            [up_n_tile // 2, FIRST_K], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
        )
        _stream_stage_weight(weight0, weight1, weight2, last_packet, subblock, (packets - 1) % up_banks, up_n_tile // 2, up_n_tile, 0, True)
    # Consume all outstanding Up weight-free events before the MIX task exits.
    for bank in pl.unroll(up_banks):
        pl.system.wait_intra_block(pl.cast(bank + 16 * subblock, pl.INT32), pipe=pl.PipeType.MTE3)
    return cache, qb_payload, qb_scale


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _stream_qkv_group(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor,
    down: pl.InOut[pl.Tensor], qb_payload: pl.InOut[pl.Tensor], qb_scale: pl.InOut[pl.Tensor],
    cache: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, down_n_tile: pl.constexpr, up_n_tile: pl.constexpr,
    query_width: pl.constexpr, up_banks: pl.constexpr,
):
    """Bind the explicitly synchronized Cube and Vector kernels to one task."""
    down, query = _stream_qkv_cube(
        payload, scales, weights, qb_payload, qb_scale, down, query,
        rows, down_m_tile, down_n_tile, up_n_tile, query_width, up_banks,
    )
    cache, qb_payload, qb_scale = _stream_qkv_vector(
        down, weights, kv_norm, angles, row_ids, slots, cache, qb_payload, qb_scale,
        rows, down_m_tile, down_n_tile, up_n_tile, query_width, (rows + 31) // 32, up_banks,
    )
    return down, qb_payload, qb_scale, cache, query


@pl.jit.inline(auto_scope=False)
def _stream_qkv_incore(
    payload: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, row_ids: pl.Tensor, slots: pl.Tensor, query: pl.Out[pl.Tensor], cache: pl.InOut[pl.Tensor],
    rows: pl.constexpr, down_m_tile: pl.constexpr, down_n_tile: pl.constexpr, up_n_tile: pl.constexpr,
    query_width: pl.constexpr,
    deps: pl.Array[1, pl.TASK_ID], dep_count: pl.constexpr, workers: pl.Scalar[pl.INDEX], up_banks: pl.constexpr,
):
    """Launch the two Cube projections and both Vector epilogues as one MIX task."""
    capacity = (pl.tensor.dim(query, 0) + rows - 1) // rows * rows
    down = pl.create_tensor([capacity, QKV_WIDTH], dtype=pl.BF16)
    qb_payload = pl.create_tensor([capacity, Q_LORA], dtype=pl.FP8E4M3FN)
    # Keep the scale buffer flat so all decode branches pass the same unit stride to the shared AIV kernel.
    qb_scale = pl.create_tensor([capacity * (Q_LORA // 32)], dtype=pl.FP8E8M0)
    with pl.spmd(
        workers, name_hint="qkv_stream_mix", sync_start=True,
        deps=[deps[i] for i in range(dep_count)],
    ):
        _down, _qb_payload, _qb_scale, cache, query = _stream_qkv_group(
            payload, scales, weights, kv_norm, angles, row_ids, slots,
            down, qb_payload, qb_scale, cache, query, rows, down_m_tile, down_n_tile, up_n_tile, query_width, up_banks,
        )
    return query, cache


@pl.jit.inline(auto_scope=False)
def qkv_proj(
    payload: pl.Tensor, native_scales: pl.Tensor, kv_norm: pl.Tensor,
    wqkv: pl.Tensor, rope_table: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor], rows: pl.Scalar[pl.INDEX], query: pl.Out[pl.Tensor],
    deps: pl.Array[1, pl.TASK_ID], dep_count: pl.constexpr,
    query_width: pl.constexpr,
):
    """Project logical rows using a contiguous INT16 scale backing and native RoPE metadata."""
    clusters = pl.system.available_cluster_count()
    workers = pl.min(NATIVE_CORES, pl.min(clusters, pl.max(1, pl.system.available_aiv_count() // 2)))
    if rows > 128 and rows <= QKV_TILE_ROWS and workers == QKV_CLUSTERS:
        query, window_cache = qkv_lora_incore(
            payload, native_scales, wqkv, kv_norm, rope_table, positions, slots,
            query, window_cache, QKV_TILE_ROWS, 128, 112, 256, query_width, deps, dep_count,
        )
    elif rows > 80 and rows <= 128 and workers == QKV_CLUSTERS:
        query, window_cache = qkv_lora_incore(
            payload, native_scales, wqkv, kv_norm, rope_table, positions, slots,
            query, window_cache, 128, 128, 64, 512, query_width, deps, dep_count,
        )
    elif rows > 0 and rows <= 32 and workers == QKV_CLUSTERS:
        query, window_cache = qkv_lora_incore(
            payload, native_scales, wqkv, kv_norm, rope_table, positions, slots,
            query, window_cache, 32, 32, 64, 512, query_width, deps, dep_count,
        )
    elif rows > 32 and rows <= 64 and workers == QKV_CLUSTERS:
        query, window_cache = qkv_lora_incore(
            payload, native_scales, wqkv, kv_norm, rope_table, positions, slots,
            query, window_cache, 64, 64, 64, 512, query_width, deps, dep_count,
        )
    elif rows > 64 and rows <= 80 and workers == QKV_CLUSTERS:
        query, window_cache = qkv_lora_incore(
            payload, native_scales, wqkv, kv_norm, rope_table, positions, slots,
            query, window_cache, 80, 80, 64, 512, query_width, deps, dep_count,
        )
    elif rows > 0:
        # The indexed projection fits three 192-column packets in L1.
        # The 256-column projection uses two packets and one packing buffer.
        query, window_cache = _stream_qkv_incore(
            payload, native_scales, wqkv, kv_norm, rope_table, positions, slots,
            query, window_cache, QKV_TILE_ROWS, 128, 112, 192 if query_width % 192 == 0 else 256,
            query_width, deps, dep_count, workers, 3 if query_width % 192 == 0 else 2,
        )
    return query


def golden_rope_interleave(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply adjacent-pair rotary embedding to the final dimension."""
    value = x.float().unflatten(-1, (-1, 2))
    real, imag = value.unbind(dim=-1)
    if inverse:
        sin = -sin
    while cos.ndim < real.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    rotated = torch.stack((real * cos - imag * sin, imag * cos + real * sin), dim=-1)
    return rotated.flatten(-2).to(x.dtype)


def golden_rope_tail(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Rotate the trailing 2*cos.shape[-1] lanes as adjacent (real, imag) pairs."""
    rope_dim = cos.shape[-1] * 2
    rotated = golden_rope_interleave(x[..., -rope_dim:], cos, sin, inverse)
    return torch.cat((x[..., :-rope_dim], rotated), dim=-1)


def golden_window_workspace(packed_history, history_slots, current):
    from quant import dequantize_mxfp8_cache, unpack_quantized_cache

    packed = packed_history.reshape(-1, WINDOW_CACHE_BYTES)[history_slots.long().clamp_min(0)]
    payload, scale = unpack_quantized_cache(packed, False)
    history = dequantize_mxfp8_cache(payload, scale).bfloat16()
    history.masked_fill_(history_slots[:, None] < 0, 0)
    return torch.cat((history, current.reshape(-1, HEAD_DIM)))


def golden_qkv_proj_rope(
    x: torch.Tensor,
    wq_a: torch.Tensor,
    wq_a_scale: torch.Tensor | None,
    q_norm_weight: torch.Tensor,
    wq_b: torch.Tensor,
    wq_b_scale: torch.Tensor | None,
    wkv: torch.Tensor,
    wkv_scale: torch.Tensor | None,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    sequential_query: bool = False,
    qa_scale_alg: int = 0,
    input_scale_alg: int = 0,
    mhc_quantized_input: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project normalized query latent and shared KV, then rotate their RoPE tails."""
    from quant import unpack_fp8_nz

    if wq_a.dtype == torch.float8_e4m3fn:
        wq_a = unpack_fp8_nz(wq_a)
    if wq_b.dtype == torch.float8_e4m3fn:
        wq_b = unpack_fp8_nz(wq_b)
    if wkv.dtype == torch.float8_e4m3fn:
        wkv = unpack_fp8_nz(wkv)

    def project(value, weight, scale, *, scale_alg=0, quantized_input=None):
        if sequential_query and scale is not None:
            return golden_gemm_bf16_via_mxfp8_to_bf16_sequential(
                value, weight, scale, scale_alg=scale_alg, quantized_input=quantized_input,
            )
        return golden_mxfp8_linear_grouped_sum(
            value, weight, scale, scale_alg=scale_alg, quantized_input=quantized_input,
        )

    if wq_a_scale is not None:
        projected = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(
            x, wq_a, wq_a_scale, scale_alg=input_scale_alg, quantized_input=mhc_quantized_input,
        )
    else:
        projected = golden_mxfp8_linear_grouped_sum(x, wq_a, wq_a_scale, scale_alg=input_scale_alg)
    qr = golden_rms_norm(projected, q_norm_weight)
    head_dim = wkv.shape[-1]
    num_heads = wq_b.shape[-1] // head_dim
    q = project(qr, wq_b, wq_b_scale, scale_alg=qa_scale_alg).unflatten(-1, (num_heads, head_dim))
    projected_kv = project(
        x, wkv, wkv_scale, scale_alg=input_scale_alg, quantized_input=mhc_quantized_input,
    )
    kv = golden_rms_norm(projected_kv, kv_norm_weight)
    q = golden_rope_tail(q, cos, sin)
    kv = golden_rope_tail(kv, cos, sin)
    return q, kv, qr


def build_qkv_test_specs(active, capacity):
    """Build model-sized NZ weights, packed MX scales, and canary output buffers."""
    from golden import ScalarSpec, TensorSpec
    from quant import generate_mxfp8_weight_kn, pack_fp8_nz, pack_mx_a_scale
    from quant import _quantize_mxfp8_activation, encode_e8m0

    padded = (capacity + 79) // 80 * 80
    values = {}

    def inputs():
        if values:
            return values
        generator = torch.Generator().manual_seed(17)
        source = torch.randn(padded, D, generator=generator).bfloat16()
        source[active:] = 0
        payload, scale = _quantize_mxfp8_activation(source, scale_alg=0)
        values["payload"] = payload.flatten(-2)
        codes = pack_mx_a_scale(encode_e8m0(scale)).reshape(1, -1)
        values["scales"] = codes.view(torch.float8_e8m0fnu)
        for name, width, reduction, seed in (("wq_a", Q_LORA, D, 19),
                                             ("wq_b", LOCAL_H * HEAD_DIM, Q_LORA, 23),
                                             ("wkv", HEAD_DIM, D, 29)):
            weight, scales = generate_mxfp8_weight_kn(width, reduction, reduction**-0.5, seed=seed)
            values[name] = pack_fp8_nz(weight)
            values[name + "_scale"] = scales
        values["q_norm_weight"] = torch.ones(Q_LORA, dtype=torch.bfloat16)
        return values

    fp8, scale_dtype = torch.float8_e4m3fn, torch.float8_e8m0fnu
    shapes = (
        ("payload", [padded, D], fp8), ("scales", [1, padded * (D // 32)], scale_dtype),
        ("wq_a", [D, Q_LORA], fp8), ("wq_a_scale", [D // 32, Q_LORA], scale_dtype),
        ("q_norm_weight", [Q_LORA], torch.bfloat16),
        ("wq_b", [Q_LORA, LOCAL_H * HEAD_DIM], fp8),
        ("wq_b_scale", [Q_LORA // 32, LOCAL_H * HEAD_DIM], scale_dtype),
        ("wkv", [D, HEAD_DIM], fp8), ("wkv_scale", [D // 32, HEAD_DIM], scale_dtype),
    )
    specs = [TensorSpec(name, shape, dtype, init_value=lambda name=name: inputs()[name])
             for name, shape, dtype in shapes]
    for name, width in (("query_latent", Q_LORA), ("query", LOCAL_H * HEAD_DIM), ("kv_projection", HEAD_DIM)):
        specs.append(TensorSpec(name, [capacity, width], torch.bfloat16, init_value=13.0))
    specs.append(TensorSpec("scale_codes", [1, padded * (Q_LORA // 32)], torch.uint8, init_value=255))
    return specs + [ScalarSpec("num_tokens", torch.int32, active)]


def _golden_input_projection(values, active, weight_name):
    from quant import decode_e8m0, unpack_mx_a_scale, unpack_fp8_nz

    padded = values["payload"].shape[0]
    codes = values["scales"].view(torch.uint8).reshape(padded, D // 32)
    scales = decode_e8m0(unpack_mx_a_scale(codes))[:active].repeat_interleave(32, dim=-1)
    source = (values["payload"][:active].float() * scales).bfloat16()
    weight = unpack_fp8_nz(values[weight_name])
    projected = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(source, weight, values[weight_name + "_scale"])
    return source, projected


def golden_qkv_test(values):
    """Compute raw KV and the requested query outputs with K32 accumulation."""
    from gemm import golden_gemm_bf16_via_mxfp8_to_bf16_sequential as project
    from quant import unpack_fp8_nz

    active = int(values["num_tokens"])
    if active == 0:
        return
    source, kv = _golden_input_projection(values, active, "wkv")
    values["kv_projection"][:active].copy_(kv)
    projected = project(source, unpack_fp8_nz(values["wq_a"]), values["wq_a_scale"])
    latent = golden_rms_norm(projected, values["q_norm_weight"])
    query = project(latent, unpack_fp8_nz(values["wq_b"]), values["wq_b_scale"])
    values["query_latent"][:active].copy_(latent)
    values["query"][:active].copy_(query.bfloat16())


def compare_qkv_padding(actual, expected, *, inputs, **kwargs):
    """Check raw E8M0 padding codes after unpacking the M16 layout."""
    from quant import unpack_mx_a_scale

    rows = unpack_mx_a_scale(actual.reshape(-1, Q_LORA // 32))
    padding = rows[int(inputs["num_tokens"]):]
    nonzero = torch.count_nonzero(padding).item()
    return nonzero == 0, f"{nonzero} nonzero Q-B padding scale bytes"


def compare_qkv_output(actual, expected, *, inputs, **kwargs):
    """Check the active prefix and require exact preservation of inactive output rows."""
    from golden import ratio_allclose

    active = int(inputs["num_tokens"])
    compare = ratio_allclose(atol=1e-2, rtol=1.0 / 128, valid_rows=active)
    passed, detail = compare(actual, expected, inputs=inputs, **kwargs)
    tail_ok = torch.equal(actual[active:], expected[active:])
    return passed and tail_ok, f"{detail}; inactive canary preserved={tail_ok}"



def pack_qkv_proj_weights(
    wq_a, wq_a_scale, wq_b, wq_b_scale, wkv, wkv_scale, q_norm_weight,
    index_wq_b=None, index_wq_b_scale=None,
):
    """Pack one layer of E4M3 weights, INT16 E8M0 pairs and BF16 gamma."""
    from quant import unpack_fp8_nz, unpack_mx_b_scale

    def weight_bytes(weight):
        return unpack_fp8_nz(weight).transpose(0, 1).contiguous().view(torch.uint8)

    def scale_bytes(scale):
        logical = unpack_mx_b_scale(scale.view(torch.uint8))
        return torch.stack((logical[::2], logical[1::2]), dim=-1)

    down = torch.cat((weight_bytes(wq_a), weight_bytes(wkv)))
    down_scale = torch.cat((scale_bytes(wq_a_scale), scale_bytes(wkv_scale)), dim=1)
    gamma = (q_norm_weight * 0.5).contiguous().view(torch.uint8)
    up = weight_bytes(wq_b)
    up_scale = scale_bytes(wq_b_scale)
    if index_wq_b is not None:
        up = torch.cat((up, weight_bytes(index_wq_b)))
        up_scale = torch.cat((up_scale, scale_bytes(index_wq_b_scale)), dim=1)
    parts = (down, down_scale, up, up_scale, gamma)
    return torch.cat(tuple(part.flatten() for part in parts))



def zero_qkv_proj_weights(shape):
    """Initialize a packed zero-weight bank with unit MX scales."""
    width = shape[-1]
    up_width = QUERY_WIDTH + (INDEX_QUERY_WIDTH if width == NATIVE_INDEXED_WEIGHT_BYTES else 0)
    if width not in (NATIVE_WEIGHT_BYTES, NATIVE_INDEXED_WEIGHT_BYTES):
        raise ValueError("Invalid packed QKV width")
    down_end = QKV_WIDTH * D
    down_scale_end = down_end + QKV_WIDTH * (D // 32)
    up_end = down_scale_end + up_width * Q_LORA
    packed = torch.zeros(shape, dtype=torch.uint8)
    packed[..., down_end:down_scale_end] = 127
    packed[..., up_end:up_end + up_width * (Q_LORA // 32)] = 127
    return packed


def unpack_qkv_proj_weights(packed):
    """Recover one layer's NZ weights and B-NN scales for the Torch golden."""
    from quant import pack_fp8_nz, pack_mx_b_scale

    if packed.ndim != 1 or packed.dtype != torch.uint8:
        raise ValueError("Expected one packed uint8 QKV row")
    width = packed.numel()
    if width not in (NATIVE_WEIGHT_BYTES, NATIVE_INDEXED_WEIGHT_BYTES):
        raise ValueError("Invalid packed QKV width")
    up_width = QUERY_WIDTH + (INDEX_QUERY_WIDTH if width == NATIVE_INDEXED_WEIGHT_BYTES else 0)
    down, down_scale, up, up_scale, gamma = packed.split((
        QKV_WIDTH * D, QKV_WIDTH * (D // 32),
        up_width * Q_LORA, up_width * (Q_LORA // 32), 2 * Q_LORA,
    ))

    def weight_layout(value):
        return pack_fp8_nz(value.transpose(0, 1).contiguous().view(torch.float8_e4m3fn))

    def scale_layout(value):
        logical = value.transpose(1, 2).reshape(-1, value.shape[1])
        return pack_mx_b_scale(logical.contiguous()).view(torch.float8_e8m0fnu)

    down = down.reshape(QKV_WIDTH, D)
    down_scale = down_scale.reshape(D // 64, QKV_WIDTH, 2)
    up = up.reshape(up_width, Q_LORA)
    up_scale = up_scale.reshape(Q_LORA // 64, up_width, 2)
    weights = {
        "wq_a": weight_layout(down[:Q_LORA]), "wq_a_scale": scale_layout(down_scale[:, :Q_LORA]),
        "wkv": weight_layout(down[Q_LORA:]), "wkv_scale": scale_layout(down_scale[:, Q_LORA:]),
        "wq_b": weight_layout(up[:QUERY_WIDTH]), "wq_b_scale": scale_layout(up_scale[:, :QUERY_WIDTH]),
        "q_norm_weight": gamma.view(torch.bfloat16) * 2,
    }
    if width == NATIVE_INDEXED_WEIGHT_BYTES:
        weights["index_wq_b"] = weight_layout(up[QUERY_WIDTH:])
        weights["index_wq_b_scale"] = scale_layout(up_scale[:, QUERY_WIDTH:])
    return weights


QKV_UNPACKED_INPUTS = ("wq_a", "wq_a_scale", "q_norm_weight", "wq_b", "wq_b_scale", "wkv", "wkv_scale")


def decode_qkv_fixture_names(param_names, *, indexed=False, keep_unpacked=False):
    """List original fixture operands and output buffers for the Torch reference."""
    original = QKV_UNPACKED_INPUTS + (("index_wq_b", "index_wq_b_scale") if indexed else ())
    names = [name for name in param_names if name != "wqkv"]
    return names if keep_unpacked else names + list(original)


def prepare_decode_qkv_specs(specs, args, param_names, golden_fn, *, indexed=False, keep_unpacked=False):
    """Prepare the native dispatch ABI and retain original weights for the golden."""
    from golden import ScalarSpec, TensorSpec

    source = Path(args.golden_data).resolve() if args.golden_data else None
    weight_names = QKV_UNPACKED_INPUTS + (("index_wq_b", "index_wq_b_scale") if indexed else ())
    weight_bytes = NATIVE_INDEXED_WEIGHT_BYTES if indexed else NATIVE_WEIGHT_BYTES
    reference_weights = {}
    if source is not None:
        specs = []
        for name in param_names:
            if name == "wqkv":
                continue
            if name == "num_tokens":
                specs.append(ScalarSpec(name, torch.int32, args.tokens))
                continue
            path = source / "in" / f"{name}.pt"
            if not path.is_file():
                path = source / "out" / f"{name}.pt"
            if not path.is_file():
                raise ValueError(
                    f"Replay bundle lacks required tensor {name!r}. Regenerate it with --save-data at this revision."
                )
            value = torch.load(path, mmap=True, weights_only=True)
            specs.append(TensorSpec(name, list(value.shape), value.dtype))
    elif not args.compile_only:
        reference_weights = {
            spec.name: spec.create_tensor() for spec in specs if spec.name in weight_names
        }
    if not keep_unpacked:
        specs = [spec for spec in specs if spec.name not in weight_names]
    elif reference_weights:
        for spec in specs:
            if spec.name in reference_weights:
                spec.init_value = reference_weights[spec.name]

    packed = None
    packed_path = None
    if source is not None:
        packed_path = next(
            (source / "in" / name for name in ("wqkv.pt", "packed_qkv.pt") if (source / "in" / name).is_file()), None,
        )
    if not args.compile_only:
        if source is None:
            weights = reference_weights
        elif packed_path is not None:
            packed = torch.load(packed_path, mmap=True, weights_only=True)
        else:
            weights = {
                name: torch.load(source / "in" / f"{name}.pt", mmap=True, weights_only=True)
                for name in weight_names
            }
        if packed is None:
            packed = pack_qkv_proj_weights(
                weights["wq_a"], weights["wq_a_scale"], weights["wq_b"], weights["wq_b_scale"],
                weights["wkv"], weights["wkv_scale"], weights["q_norm_weight"],
                weights.get("index_wq_b"), weights.get("index_wq_b_scale"),
            )
        if packed.shape != (weight_bytes,) or packed.dtype != torch.uint8:
            raise ValueError("wqkv does not match the V4.1 QKV weight ABI")

    by_name = {spec.name: spec for spec in specs}
    by_name["wqkv"] = TensorSpec("wqkv", [weight_bytes], torch.uint8, init_value=packed)
    specs = [by_name[name] for name in param_names]

    def reference(tensors):
        tensors.update(reference_weights)
        golden_fn(tensors)

    if source is None or packed is None or (source / "in" / "wqkv.pt").is_file():
        return specs, source, None, reference
    replay_dir = TemporaryDirectory(prefix="decode-qkv-replay-")
    replay = Path(replay_dir.name)
    # The packed input is added beside links so the original replay stays immutable.
    (replay / "in").mkdir()
    for tensor_path in (source / "in").glob("*.pt"):
        (replay / "in" / tensor_path.name).symlink_to(tensor_path)
    if (source / "out").is_dir():
        (replay / "out").symlink_to(source / "out", target_is_directory=True)
    if packed_path is None:
        torch.save(packed, replay / "in" / "wqkv.pt")
    else:
        (replay / "in" / "wqkv.pt").symlink_to(packed_path)
    return specs, replay, replay_dir, reference


@pl.jit
def packed_q_window_test(projected: pl.Tensor, q_weight: pl.Tensor, kv_weight: pl.Tensor,
                         cos: pl.Tensor, sin: pl.Tensor, slots: pl.Tensor[[T_DYN], pl.INT64],
                         latent: pl.InOut[pl.Tensor], cache: pl.InOut[pl.Tensor],
                         payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32]):
    pl.system.set_outer_calendar_hash(active)
    _q_norm_with_outputs(projected, q_weight, latent, payload, scales, active, False)
    workspace = pl.create_tensor([pl.tensor.dim(projected, 0), HEAD_DIM], dtype=pl.BF16)
    positions = rope_row_ids(pl.tensor.dim(projected, 0))
    store_slots = standalone_window_writers(slots, active, cache)
    _staged = prefill_window_kv(
        cache, slots, 0, projected, kv_weight, cos, sin, store_slots, active, workspace, Q_LORA,
        pl.system.available_aiv_count(), rope_positions=positions,
    )
    return latent, cache, payload, scales


def packed_q_window_specs(rows, active):
    """Use different group magnitudes per row and leave one physical cache page untouched."""
    from golden import ScalarSpec, TensorSpec

    row = torch.arange(rows)[:, None]
    column = torch.arange(QKV_WIDTH)[None, :]
    values = torch.exp2(((row + column // 32) % 5 - 2).float())
    # Give all 16 rows in each Q tile distinct sums of squares to expose cross-row reductions.
    values[:, :Q_LORA] *= (row % MX_M_TILE + 1).float()
    sign = torch.randint(2, values.shape, generator=torch.Generator().manual_seed(31)) * 2 - 1
    # With 1023 active rows the last store targets slot 254. The full-cache
    # comparison checks that its UB padding does not reach sentinel slot 255.
    slots = torch.arange(rows)
    slots = torch.where(slots % 512 >= 384, slots // 512 * 128 + slots % 128, -1)
    if 0 < active < rows:
        # Different workers claim slot 254. The last active row must win.
        slots[0] = slots[active - 1]
    return [
        TensorSpec("projected", [rows, QKV_WIDTH], torch.bfloat16, init_value=(sign * values).bfloat16()),
        TensorSpec("q_weight", [Q_LORA], torch.bfloat16, init_value=1.0),
        TensorSpec("kv_weight", [HEAD_DIM], torch.bfloat16, init_value=1.0),
        TensorSpec("cos", [rows, 32], torch.float32, init_value=0.0),
        TensorSpec("sin", [rows, 32], torch.float32, init_value=1.0),
        TensorSpec("slots", [rows], torch.int64, init_value=slots),
        TensorSpec("latent", [rows, Q_LORA], torch.bfloat16, init_value=13.0),
        TensorSpec("cache", [(rows + 511) // 512 + 1, 128, 1, WINDOW_CACHE_BYTES], torch.uint8, init_value=91),
        TensorSpec("payload", [rows, Q_LORA], torch.float8_e4m3fn),
        TensorSpec("scales", [1, rows * (Q_LORA // 32)], torch.float8_e8m0fnu),
        ScalarSpec("active", torch.int32, active),
    ]


def golden_packed_q_window(values):
    from quant import _quantize_mxfp8_activation, encode_e8m0, pack_mx_a_scale
    from quant import pack_quantized_cache, quantize_mxfp8_cache

    active = int(values["active"])
    q, kv = values["projected"][:active].split((Q_LORA, HEAD_DIM), dim=-1)
    normalized = golden_rms_norm(q, values["q_weight"])
    payload, scales = _quantize_mxfp8_activation(normalized, scale_alg=0)
    values["payload"].zero_()
    values["payload"][:active].copy_(payload.reshape_as(q))
    codes = torch.zeros(values["payload"].shape[0], Q_LORA // 32, dtype=torch.uint8)
    codes[:active] = encode_e8m0(scales)
    values["scales"].view(torch.uint8).copy_(pack_mx_a_scale(codes).reshape(1, -1))
    rotated = golden_rope_tail(golden_rms_norm(kv, values["kv_weight"]), values["cos"][:active], values["sin"][:active])
    slots = values["slots"][:active]
    valid = slots >= 0
    encoded = pack_quantized_cache(*quantize_mxfp8_cache(rotated[valid]))
    # Apply writes in token order. Advanced indexing has no defined winner for duplicate slots.
    cache = values["cache"].reshape(-1, WINDOW_CACHE_BYTES)
    for slot, record in zip(slots[valid].tolist(), encoded, strict=True):
        cache[slot].copy_(record)


def compare_packed_bytes(actual, expected, **kwargs):
    differences = (actual.contiguous().view(torch.uint8) != expected.contiguous().view(torch.uint8)).sum().item()
    return differences == 0, f"{differences} differing bytes"


@pl.jit
def main_cache_read_test(cache: pl.Tensor, slots: pl.Tensor, kv: pl.InOut[pl.Tensor]):
    pl.system.set_outer_calendar_hash(pl.tensor.dim(slots, 0))
    _main = prepare_prefill_main(cache, slots, pl.tensor.dim(slots, 0), kv, 1)
    return kv


def main_cache_read_specs(rows=64 * MAIN_BATCH_ROWS + MAIN_ROW_TILE + 3):
    """Exercise consecutive, mixed and empty batches and protect both ends of the output."""
    from golden import TensorSpec
    from quant import pack_quantized_cache, quantize_mxfp4_cache

    pages = 65
    data = torch.randn(pages + 1, MAIN_ROW_TILE, 1, HEAD_DIM, generator=torch.Generator().manual_seed(37))
    cache = pack_quantized_cache(*quantize_mxfp4_cache(data, 16, "e4m3"))
    # Shuffle the source spans while keeping each 64-row span contiguous.
    index = torch.arange(rows, dtype=torch.int32)
    page = (index // MAIN_ROW_TILE * 37) % pages
    slots = page * MAIN_ROW_TILE + index % MAIN_ROW_TILE + 7
    # Keep both ends of the first tile consecutive but swap two interior rows.
    slots[5:7] = slots[5:7].flip(0)
    slots[MAIN_ROW_TILE:2 * MAIN_ROW_TILE] = -1
    slots[2 * MAIN_ROW_TILE] = -1
    slots[2 * MAIN_ROW_TILE + 1] = 0
    # A single discontinuity in the last tile must also trigger the fallback.
    late = 2 * MAIN_BATCH_ROWS - 9
    slots[late:late + 2] = slots[late:late + 2].flip(0)
    slots[2 * MAIN_BATCH_ROWS:3 * MAIN_BATCH_ROWS] = -1
    slots[-2] = -1
    return [
        TensorSpec("cache", list(cache.shape), torch.uint8, init_value=cache),
        TensorSpec("slots", [rows], torch.int32, init_value=slots),
        TensorSpec("kv", [rows + 2, HEAD_DIM], torch.bfloat16, init_value=13.0),
    ]


def golden_main_cache_read(values):
    from quant import dequantize_mxfp4_cache, unpack_quantized_cache

    payload, scales = unpack_quantized_cache(values["cache"], fp4=True)
    rows = dequantize_mxfp4_cache(payload, scales, 16, "e4m3").reshape(-1, HEAD_DIM)
    slots = values["slots"]
    valid = slots >= 0
    values["kv"][1:-1][valid] = rows[slots[valid]].bfloat16()


if __name__ == "__main__":
    import argparse
    from golden import run

    parser = argparse.ArgumentParser(description="Validate QKV projections against the model golden")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    config = {"backend_type": args.backend_type, "execution_mode": False, "device_id": args.device}
    outputs = ("query_latent", "query", "kv_projection")
    for active, capacity in ((72, 80), (1024, 1024)):
        result = run(
            a5_default_runtime="host_build_graph",
            fn=qkv_test,
            specs=build_qkv_test_specs(active, capacity),
            golden_fn=golden_qkv_test,
            compare_fn={**dict.fromkeys(outputs, compare_qkv_output), "scale_codes": compare_qkv_padding},
            config=config,
            compile_only=args.compile_only,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
    for active, capacity in ((1023, 1024), (1024, 1024), (4096, 4096)):
        result = run(
            a5_default_runtime="host_build_graph", fn=packed_q_window_test,
            specs=packed_q_window_specs(capacity, active), golden_fn=golden_packed_q_window,
            compare_fn={name: compare_packed_bytes for name in ("latent", "payload", "scales", "cache")},
            config=config, compile_only=args.compile_only,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
    for rows in (64 * MAIN_ROW_TILE - 1, 64 * MAIN_BATCH_ROWS + MAIN_ROW_TILE + 3):
        result = run(
            a5_default_runtime="host_build_graph", fn=main_cache_read_test,
            specs=main_cache_read_specs(rows), golden_fn=golden_main_cache_read, rtol=0, atol=0,
            config=config, compile_only=args.compile_only,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
