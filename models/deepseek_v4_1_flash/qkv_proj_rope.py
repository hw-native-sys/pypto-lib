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

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pypto.language as pl
import torch

from config import COMPRESSED_CACHE_BYTES, DECODE_MAX_TOKENS, FLASH as M, WINDOW_CACHE_BYTES
from gemm import (
    MX_M_TILE, MX_K_TILE,
    golden_gemm_bf16_via_mxfp8_to_bf16_sequential, golden_mxfp8_linear_grouped_sum,
)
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

QUERY_WIDTH = LOCAL_H * HEAD_DIM
INDEX_QUERY_WIDTH = M.index_n_heads * M.index_head_dim
QKV_WIDTH = Q_LORA + HEAD_DIM

NATIVE_QKV_ROW_TILE = 16
NATIVE_CORES = 32
NATIVE_WEIGHT_BYTES = QKV_WIDTH * (D + D // 32) + QUERY_WIDTH * (Q_LORA + Q_LORA // 32) + 2 * Q_LORA
NATIVE_INDEXED_WEIGHT_BYTES = NATIVE_WEIGHT_BYTES + INDEX_QUERY_WIDTH * (Q_LORA + Q_LORA // 32)

KERNELS = Path(__file__).parent / "kernels"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
QKV_PROJ_SOURCE = KERNELS / "qkv.cpp"

INCLUDE_CANDIDATES = (KERNELS, CANN / "asc", CANN / "asc/include", CANN / "asc/include/basic_api", CANN / "include")
INCLUDES = tuple(path for path in INCLUDE_CANDIDATES if path.is_dir())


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
DECODE_QA_N_TILE = 128 if DECODE_Q_M_TILE == PROJ_WIDE_M_TILE else 64
DECODE_QA_K_TILE = 128 if DECODE_Q_M_TILE == PROJ_WIDE_M_TILE else 256
WINDOW_PUBLISH_WORKER_TILE = 12
NATIVE_VALIDATION_WORKERS = 32
# Reference KV rows per rank for the compiled prefill schedule.
PREFILL_KV_TUNING_TOKENS = 1024
PREFILL_KV_MAX_WORKERS = 8
PREFILL_KV_M_TILE = 128 if PREFILL_KV_TUNING_TOKENS <= 128 else 256
PREFILL_KV_K_TILE = 128
PREFILL_KV_PREFETCH_FOUR_PANELS = PREFILL_KV_M_TILE == 128
_PREFILL_KV_M_TILES = (PREFILL_KV_TUNING_TOKENS + PREFILL_KV_M_TILE - 1) // PREFILL_KV_M_TILE
PREFILL_KV_N_TILE = KV_N_TILE
if not PREFILL_KV_PREFETCH_FOUR_PANELS:
    if _PREFILL_KV_M_TILES * (HEAD_DIM // 256) >= PREFILL_KV_MAX_WORKERS:
        PREFILL_KV_N_TILE = 256
    elif _PREFILL_KV_M_TILES * (HEAD_DIM // 128) >= PREFILL_KV_MAX_WORKERS:
        PREFILL_KV_N_TILE = 128
Q_NORM_FOLD = 1024
Q_NORM_SCALE_GROUP_TILE = ((Q_LORA // 64 + 7) // 8) * 8
WINDOW_HEAD_DIM = 512

# Window tiling.
WINDOW_ROW_TILE = 8
# Thirty-two 528-byte rows span whole 512-byte cache lines. Assign every
# write to the same slot to one worker, even when the slot list repeats.
WINDOW_OWNER_ROWS = 32
WINDOW_PAGE_SIZE = 128
WINDOW_SLOT_TILE = 128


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
def q_norm_packed(projected: pl.Tensor, weight: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor,
                        rows: pl.Scalar[pl.INT32]):
    """Quantize normalized Q rows directly for Q-B when no caller needs their BF16 copy."""
    capacity = pl.tensor.dim(payload, 0)
    chunks = capacity // MX_M_TILE
    workers = pl.max(1, pl.min(chunks, 2 * pl.system.available_cluster_count()))
    for block in pl.spmd(workers, name_hint="q_norm_quant_packed"):
        gamma = pl.load(weight, [0], [Q_LORA], target_memory=pl.Mem.Vec)
        for chunk in pl.range(block, chunks, pl.tile.get_block_num()):
            row = chunk * MX_M_TILE
            active = pl.max(0, pl.min(MX_M_TILE, rows - row))
            source = pl.load(projected, [row, 0], [MX_M_TILE, Q_LORA], target_memory=pl.Mem.Vec)
            norm = pl.create_tile([MX_M_TILE * Q_LORA], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            _q_normalize_rows(source, gamma, norm, MX_M_TILE, True)
            norm2d = pl.reshape(norm, [MX_M_TILE, Q_LORA])
            valid = pl.set_validshape(norm2d, active, Q_LORA)
            padded = pl.fillpad(valid, pad_value=pl.PadValue.zero)
            padded = pl.set_validshape(padded, MX_M_TILE, Q_LORA)
            mxmax = pl.create_tile([1, MX_M_TILE * (Q_LORA // 32)], dtype=pl.BF16)
            mxsf = pl.create_tile([1, MX_M_TILE * (Q_LORA // 32)], dtype=pl.BF16)
            q, sf = pl.tile.quant_mx_raw(padded, mxmax, mxsf, group_axis=1)
            # One uint16 holds two adjacent exponents. Interleave 16 rows per
            # pair: each 128-lane write covers eight pairs across the M16 band.
            row_pairs = pl.reinterpret_view(sf, pl.UINT16, shape=[MX_M_TILE * (Q_LORA // 64)])
            packed_pairs = pl.create_tile([MX_M_TILE * Q_NORM_SCALE_GROUP_TILE], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=128)
                lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
                tile_row = pl.reg.bitwise_and(lane, pl.reg.broadcast(15, lanes=128, dtype=pl.UINT16))
                source_offset = pl.reg.muls(tile_row, Q_LORA // 64, full)
                pair = pl.reg.shift_rights(lane, 4, full)
                source_idx = pl.reg.add(source_offset, pair, full)
                for group in pl.hardware_loop((Q_LORA // 64) // 8):
                    values = pl.reg.gather(row_pairs, source_idx, full, base_offset=group * 8)
                    _saved = pl.reg.store(packed_pairs, group * 128, values)
                tail = pl.reg.active_mask(((Q_LORA // 64) % 8) * MX_M_TILE, lanes=128)
                end = pl.reg.gather(row_pairs, source_idx, tail, base_offset=(Q_LORA // 64) // 8 * 8)
                _saved = pl.reg.store(packed_pairs, ((Q_LORA // 64) // 8) * 128, end, tail)
            pl.store(pl.reinterpret_view(q, pl.FP8E4M3FN), [row, 0], payload)
            out_bytes = pl.reinterpret_view(packed_pairs, pl.UINT8, shape=[1, 2 * MX_M_TILE * Q_NORM_SCALE_GROUP_TILE])
            out_codes = pl.reinterpret_view(out_bytes, pl.FP8E8M0)
            out_codes = pl.set_validshape(out_codes, 1, MX_M_TILE * (Q_LORA // 32))
            pl.store(out_codes, [0, row * (Q_LORA // 32)], scales)


@pl.jit.inline(auto_scope=False)
def q_norm_quant(
    projected: pl.Tensor,
    weight: pl.Tensor,
    latent: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INT32],
):
    """Normalize latent rows and write M16-packed MXFP8 outputs."""
    capacity = pl.tensor.dim(payload, 0)
    scale_rows = capacity // MX_M_TILE * (Q_LORA // 64)
    scale_blocks = pl.reshape(scales, [scale_rows, MX_M_TILE * 2])
    # Use half-tiles when all packed groups fit across the available Vector cores.
    available_vectors = 2 * pl.system.available_cluster_count()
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
                latent_tile = pl.reshape(normalized, [MX_M_TILE, Q_LORA])
                valid_latent = pl.tile.slice(latent_tile, [MX_M_TILE, Q_LORA], [0, 0], valid_shape=[active, Q_LORA])
                pl.store(valid_latent, [first, 0], latent)

            with pl.reg_scope():
                empty_scale_row = pl.reg.broadcast(0, lanes=32, dtype=pl.UINT32)
                for scale_pad in pl.hardware_loop(row_tile - active):
                    scale_row_index = active + scale_pad
                    _row_scale_zeroed = pl.reg.store(row_scales, scale_row_index * 32, empty_scale_row)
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
    qb_proj(qb_payload, wq_b, qb_scales, wq_b_scale, query, tokens, LOCAL_H * HEAD_DIM, 0, qb_m_tile, qb_n_tile, qb_k_tile, qb_max_workers)
    return qb_payload, qb_scales


@pl.jit.inline(auto_scope=False)
def decode_qkv_proj(
    x_norm: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor, q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor, wq_b_scale: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor,
    query_latent: pl.Tensor, query: pl.Tensor,
    kv_projection: pl.Tensor, tokens: pl.Scalar[pl.INT32],
):
    """Quantize once for backbone decode Q and KV; FlashMLA rotates Q inside attention."""
    payload, scales, _padded_rows = qkv_quant(x_norm, tokens, row_tile=DECODE_Q_M_TILE)
    projected, qb_payload, qb_scales = prepare_qb_input(
        payload, scales, wq_a, wq_a_scale, tokens,
        DECODE_Q_M_TILE, DECODE_QA_N_TILE, DECODE_QA_K_TILE, 32, DECODE_Q_M_TILE,
    )
    q_norm_quant(projected, q_norm_weight, query_latent, qb_payload, qb_scales, tokens)
    qb_proj(qb_payload, wq_b, qb_scales, wq_b_scale, query, tokens, LOCAL_H * HEAD_DIM, 0, DECODE_Q_M_TILE, 256, 128, 32)
    kv_proj(payload, scales, wkv, wkv_scale, kv_projection, tokens,
            m_tile=80, n_tile=64, k_tile=256, max_workers=32, prefetch_four_panels=True)
    return qb_payload, qb_scales


@pl.jit.inline(auto_scope=False)
def _window_transform(
    raw: pl.Tile[[WINDOW_ROW_TILE * WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[WINDOW_ROW_TILE * 32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[WINDOW_ROW_TILE * 32], pl.FP32, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
):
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

    return rounded_rows


@pl.jit.inline(auto_scope=False)
def _window_postprocess(
    raw: pl.Tile[[WINDOW_ROW_TILE * WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[WINDOW_ROW_TILE * 32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[WINDOW_ROW_TILE * 32], pl.FP32, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
):
    rounded_rows = _window_transform(raw, weight, cosine, sine, rows)
    return _encode_window(rounded_rows, rows)


@pl.jit.inline(auto_scope=False)
def _encode_window(rounded_rows: pl.Tile[[WINDOW_ROW_TILE * WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
                   rows: pl.Scalar[pl.INDEX]):
    packed = pl.tile.create([WINDOW_ROW_TILE * WINDOW_HEAD_DIM], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    factors = pl.tile.create([WINDOW_ROW_TILE * 32], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        encode_mask = pl.reg.full_mask(lanes=64)
        group_mask = pl.reg.full_mask(lanes=2)
        lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        parity = pl.reg.bitwise_and(lanes, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), encode_mask)
        group_lanes = pl.reg.shift_lefts(parity, 5, encode_mask)
        for encode_row in pl.hardware_loop(rows):
            scale_words = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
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
                # Select the two UE8M0 exponents directly from this segment's FP32 powers of two.
                powers = pl.reg.interpret_cast(scale, dtype=pl.UINT32)
                pair = pl.reg.shift_rights(pl.reg.gather_lanes(powers, group_lanes), 23, encode_mask)
                before = pl.reg.active_mask(encode_segment * 2, lanes=64)
                through = pl.reg.active_mask(encode_segment * 2 + 2, lanes=64)
                scale_words = pl.reg.select(pl.reg.mask_xor(before, through), pair, scale_words)
            codes = pl.reg.convert(scale_words, dtype=pl.UINT8, saturate=False)
            _factors = pl.reg.store(factors, encode_row * 32, codes, pl.reg.active_mask(16, lanes=64))
    return packed, factors


@pl.jit.inline(auto_scope=False)
def _flush_window(
    inputs: pl.Tile[[WINDOW_ROW_TILE, WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[WINDOW_ROW_TILE, 32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[WINDOW_ROW_TILE, 32], pl.FP32, pl.Mem.Vec],
    targets: pl.Tile[[WINDOW_ROW_TILE], pl.INT64, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
    cache: pl.Tensor,
    transformed: pl.constexpr,
):
    raw = pl.reshape(inputs, [WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    cos = pl.reshape(cosine, [WINDOW_ROW_TILE * 32])
    sin = pl.reshape(sine, [WINDOW_ROW_TILE * 32])
    # Expose the populated prefix as valid columns for the specialized VF calls.
    raw = pl.reshape(raw, [1, WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    raw = pl.tile.slice(raw, [1, WINDOW_ROW_TILE * WINDOW_HEAD_DIM], [0, 0], valid_shape=[1, rows * WINDOW_HEAD_DIM])
    raw = pl.reshape(raw, [WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    cos = pl.reshape(cos, [1, WINDOW_ROW_TILE * 32])
    cos = pl.tile.slice(cos, [1, WINDOW_ROW_TILE * 32], [0, 0], valid_shape=[1, rows * 32])
    cos = pl.reshape(cos, [WINDOW_ROW_TILE * 32])
    sin = pl.reshape(sin, [1, WINDOW_ROW_TILE * 32])
    sin = pl.tile.slice(sin, [1, WINDOW_ROW_TILE * 32], [0, 0], valid_shape=[1, rows * 32])
    sin = pl.reshape(sin, [WINDOW_ROW_TILE * 32])
    # A constant row count lets PTOAS prove the VF buffers do not overlap.
    if transformed:
        payload, factors = _encode_window(raw, rows)
    elif rows == 2:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 2)
    elif rows == 3:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 3)
    elif rows == 4:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 4)
    elif rows == 5:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 5)
    elif rows == 6:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 6)
    elif rows == 7:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 7)
    else:
        # Keep the dynamic one-row tail: PTOAS 0.72 exhausts its layout search
        # when specializing it. A full batch reaches here with constant WINDOW_ROW_TILE.
        payload, factors = _window_postprocess(raw, weight, cos, sin, rows)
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


@pl.jit.incore
def norm_rope_publish(
    source: pl.Tensor,
    weight: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    transformed: pl.constexpr,
) -> pl.Tensor:
    """Normalize, rotate, quantize, and publish rows owned by this worker."""
    worker = pl.cast(pl.tile.get_block_idx(), pl.UINT64)
    workers = pl.cast(pl.tile.get_block_num(), pl.UINT64)
    gamma = pl.load(weight, [0], [WINDOW_HEAD_DIM], target_memory=pl.Mem.Vec)
    inputs = pl.tile.create([WINDOW_ROW_TILE, WINDOW_HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    cosv = pl.tile.create([WINDOW_ROW_TILE, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    sinv = pl.tile.create([WINDOW_ROW_TILE, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    targets = pl.tile.create([WINDOW_ROW_TILE], dtype=pl.INT64, target_memory=pl.Mem.Vec)
    pending = 0
    for base in pl.range(0, num_tokens, WINDOW_SLOT_TILE):
        count = pl.min(WINDOW_SLOT_TILE, num_tokens - base)
        slot_tile = pl.load(slots, [base], [WINDOW_SLOT_TILE], valid_shape=[count], target_memory=pl.Mem.Vec)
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
                inputs = pl.tile.gather_row(inputs, source, [pending, 0], [token, 0], [WINDOW_ROW_TILE, WINDOW_HEAD_DIM], valid_shape=[run, WINDOW_HEAD_DIM])
                cosv = pl.tile.gather_row(cosv, cosine, [pending, 0], [token, 0], [WINDOW_ROW_TILE, 32], valid_shape=[run, 32])
                sinv = pl.tile.gather_row(sinv, sine, [pending, 0], [token, 0], [WINDOW_ROW_TILE, 32], valid_shape=[run, 32])
                lane = lane + run
                pending = pending + run
                if pending == WINDOW_ROW_TILE:
                    cache = _flush_window(inputs, gamma, cosv, sinv, targets, WINDOW_ROW_TILE, cache, transformed)
                    pending = 0
            else:
                lane = lane + 1
    if pending > 0:
        cache = _flush_window(inputs, gamma, cosv, sinv, targets, pending, cache, transformed)
    return cache


@pl.jit.inline(auto_scope=False)
def window_publish(
    kv_projection: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """Fuse RMSNorm, RoPE, group-32 FP8 quantization, and window cache publication."""
    workers = pl.max(1, pl.min(num_tokens, WINDOW_PUBLISH_WORKER_TILE))
    cache_rows = pl.tensor.dim(cache, 0) * WINDOW_PAGE_SIZE
    flat_cache = pl.reshape(cache, [cache_rows, pl.tensor.dim(cache, 3)])
    with pl.spmd(workers, name_hint="norm_rope_pub_win"):
        _published = norm_rope_publish(kv_projection, kv_norm_weight, rope_cos, rope_sin, slots, flat_cache, num_tokens, transformed=False)
    return cache


# DeepInfer v4_modules/attn.py: stage history before publishing overlapping window slots.
@pl.jit.inline(auto_scope=False)
def _materialize_row(cache: pl.Tensor, slot: pl.Scalar[pl.INDEX], kv: pl.Tensor,
                     dest: pl.Scalar[pl.INDEX], fp4: pl.constexpr):
    # Both formats fit one aligned UB row. Pad only the tile, never the GM record.
    if fp4:
        nbytes = COMPRESSED_CACHE_BYTES
    else:
        nbytes = WINDOW_CACHE_BYTES
    raw = pl.tile.create([1, 544], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    raw = pl.tile.gather_row(raw, cache, [0, 0], [slot, 0], [1, 544], valid_shape=[1, nbytes])
    flat = pl.tile.reshape(raw, [544])
    fp8 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(flat, pl.INT8), pl.FP8E4M3FN)
    out = pl.tile.create([512], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    if fp4:
        packed = pl.tile.reinterpret_view(raw, pl.FP4E2M1X2)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=128)
        lanes = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        if fp4:
            sf = pl.reg.load(fp8, 256, lanes=128)
            sf32 = pl.reg.convert(sf, dtype=pl.FP32)
            codes = pl.reg.interpret_cast(pl.reg.convert(sf32, dtype=pl.BF16, rounding="R", saturate=False), dtype=pl.UINT16)
            groups = pl.reg.shift_rights(lanes, 4, mask)
            for frag in pl.unroll(4):
                v = pl.reg.convert(pl.reg.load(packed, frag * 64, lanes=64), dtype=pl.BF16)
                g = pl.reg.adds(groups, pl.cast(frag * 8, pl.UINT16), mask)
                scales = pl.reg.interpret_cast(pl.reg.gather_lanes(codes, g), dtype=pl.BF16)
                _stored = pl.reg.store(out, frag * 128, pl.reg.mul(v, scales, mask), mask)
        else:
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
def _load_prefill_pages(pool: pl.Tensor, slots: pl.Tensor, kv: pl.Tensor, offset: pl.Scalar[pl.INDEX],
                       count: pl.Scalar[pl.INDEX], fp4: pl.constexpr):
    """Slots are ordered physical source rows for this segment, not per-query top-k."""
    flat = pl.reshape(pool, [pl.tensor.dim(pool, 0) * pl.tensor.dim(pool, 1), pl.tensor.dim(pool, 3)])
    workers = pl.max(1, pl.min(count, 2 * pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="prefill_load_pages") as loaded:
        lane = pl.tile.get_block_idx()
        for row in pl.range(lane, count, workers):
            slot = pl.read(slots, [row])
            if slot >= 0:
                _materialize_row(flat, pl.cast(slot, pl.INDEX), kv, offset + row, fp4)
            elif not fp4:
                # This SWA slice may still contain a previous layer's history.
                kv[offset + row:offset + row + 1, :] = pl.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
    return loaded


@pl.jit.inline(auto_scope=False)
def _stage_current_swa(projection: pl.Tensor, weight: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
                      kv: pl.Tensor, offset: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX]):
    """Write transformed current SWA before lossy cache quantization, including non-retained rows."""
    tiles = (count + WINDOW_ROW_TILE - 1) // WINDOW_ROW_TILE
    workers = pl.max(1, pl.min(tiles, 2 * pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="prefill_current_swa") as current_ready:
        worker = pl.tile.get_block_idx()
        gamma = pl.load(weight, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
        for block in pl.range(worker, tiles, workers):
            row = block * WINDOW_ROW_TILE
            n = pl.min(WINDOW_ROW_TILE, count - row)
            a = pl.load(projection, [row, 0], [WINDOW_ROW_TILE, HEAD_DIM], valid_shape=[n, HEAD_DIM], target_memory=pl.Mem.Vec)
            c = pl.load(cos, [row, 0], [WINDOW_ROW_TILE, 32], valid_shape=[n, 32], target_memory=pl.Mem.Vec)
            s = pl.load(sin, [row, 0], [WINDOW_ROW_TILE, 32], valid_shape=[n, 32], target_memory=pl.Mem.Vec)
            a = pl.set_validshape(a, WINDOW_ROW_TILE, HEAD_DIM)
            c = pl.set_validshape(c, WINDOW_ROW_TILE, 32)
            s = pl.set_validshape(s, WINDOW_ROW_TILE, 32)
            values = _window_transform(pl.tile.reshape(a, [WINDOW_ROW_TILE * HEAD_DIM]), gamma,
                                       pl.tile.reshape(c, [WINDOW_ROW_TILE * 32]),
                                       pl.tile.reshape(s, [WINDOW_ROW_TILE * 32]), n)
            valid = pl.set_validshape(pl.tile.reshape(values, [WINDOW_ROW_TILE, HEAD_DIM]), n, HEAD_DIM)
            pl.store(valid, [offset + row, 0], kv)
    return current_ready


@pl.jit.inline(auto_scope=False)
def prepare_prefill_swa(window: pl.Tensor, history_slots: pl.Tensor, history_count: pl.Scalar[pl.INDEX],
                        projection: pl.Tensor, weight: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
                        store_slots: pl.Tensor, current_count: pl.Scalar[pl.INDEX], kv: pl.Tensor):
    """Refresh SWA slices per layer; snapshot history before replacing overlapping ring slots."""
    history_loaded = _load_prefill_pages(window, history_slots, kv, 0, history_count, False)
    current_ready = _stage_current_swa(projection, weight, cos, sin, kv, history_count, current_count)
    flat = pl.reshape(window, [pl.tensor.dim(window, 0) * pl.tensor.dim(window, 1), WINDOW_CACHE_BYTES])
    workers = pl.max(1, pl.min(current_count, WINDOW_PUBLISH_WORKER_TILE))
    current = pl.slice(kv, [current_count, HEAD_DIM], [history_count, 0])
    with pl.spmd(workers, name_hint="prefill_publish_window", deps=[history_loaded, current_ready]):
        _norm_rope_publish = norm_rope_publish(current, weight, cos, sin, store_slots, flat, current_count, transformed=True)
    return kv


@pl.jit.inline(auto_scope=False)
def prepare_prefill_main(compressed: pl.Tensor, slots: pl.Tensor, count: pl.Scalar[pl.INDEX],
                         kv: pl.Tensor, main_offset: pl.Scalar[pl.INDEX]):
    """Called by a KV source after publication. Consumers keep this slice until the next source."""
    _loaded = _load_prefill_pages(compressed, slots, kv, main_offset, count, True)
    return kv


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
):
    """Project unrotated Q using the full-tile schedule on supported prefill shapes."""
    # Fold static checks before outlining a kernel that writes full 128-row tiles.
    use_prefill = False
    if M_TILE == 128 and N_TILE == 256 and K_TILE == 128:
        if output.shape[0] >= M_TILE:
            use_prefill = width == 32768 and (
                (rows == 4096 and max_workers >= 32 and pl.system.available_cluster_count() == 32)
                or ((rows == 1024 or rows == 4096) and (max_workers == 20 or max_workers == 24)
                    and pl.system.available_cluster_count() >= max_workers)
            )
    if use_prefill:
        output = _qb_prefill_projection(
            payload, packed_weight, activation_scale, weight_scale, output, rows, row_start, max_workers,
        )
    else:
        output = _qb_tiled_projection(
            payload, packed_weight, activation_scale, weight_scale, output, rows, width, row_start,
            M_TILE, N_TILE, K_TILE, max_workers,
        )
    return output


@pl.jit.inline(auto_scope=False)
def _qb_prefill_projection(
    payload: pl.Tensor, packed_weight: pl.Tensor, activation_scale: pl.Tensor,
    weight_scale: pl.Tensor, output: pl.Tensor, rows: pl.Scalar[pl.INDEX],
    row_start: pl.Scalar[pl.INDEX], max_workers: pl.constexpr,
):
    """Project full row tiles, preparing both K halves before either MX matmul."""
    weight: pl.Tensor[[Q_LORA, packed_weight.shape[1]], pl.FP8E4M3FN, pl.NZ] = packed_weight[:, :]
    scale_rows = pl.tensor.dim(activation_scale, 1) // 40
    scale_matrix = pl.reshape(activation_scale, [scale_rows, 40])
    bands = weight_scale.shape[1] // 16
    b_packed = pl.tensor.view(weight_scale, [bands, 16 * 40], layout=pl.ND)
    if max_workers >= 32:
        workers = 32
    else:
        workers = max_workers
    for worker in pl.spmd(workers, name_hint="proj_q_b_prefill", sync_start=False):
        if max_workers >= 32:
            # At 4096 rows each worker owns one M tile for the full N range.
            first_row, last_row = 0, 1
        else:
            # Each group covers four adjacent N tiles. Split these groups evenly across workers.
            groups = rows // 128 * 32
            first = worker * groups // workers
            last = (worker + 1) * groups // workers
            first_row = first // 32
            last_row = (last + 31) // 32
        for block_row in pl.range(first_row, last_row):
            if max_workers >= 32:
                row = worker * 128
                first_wave, last_wave = 0, 32
            else:
                row = block_row * 128
                first_wave = pl.max(0, first - block_row * 32)
                last_wave = pl.min(32, last - block_row * 32)
            payload_block = pl.tensor.view(payload, [128, Q_LORA], offsets=[row, 0])
            activation = pl.load(payload_block, [0, 0], [128, Q_LORA], target_memory=pl.Mem.Mat)
            packed_scale = pl.tensor.view(scale_matrix, [128, 40], offsets=[row, 0])
            scale_view = pl.tensor.view(packed_scale, [128, 40], layout=pl.MX_A_ZZ)
            scale_a = pl.load(scale_view, [0, 0], [128, 40], target_memory=pl.Mem.Mat)
            for wave in pl.range(first_wave, last_wave):
                col_base = wave * 4 * 256
                band = pl.tensor.view(b_packed, [16, 640], offsets=[col_base // 16, 0])
                scale_view_b = pl.tensor.view(band, [40, 256], layout=pl.MX_B_NN)
                scale_b = pl.load(scale_view_b, [0, 0], [40, 256], target_memory=pl.Mem.Mat)
                w0: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[0], pl.Mem.Mat] = pl.load(
                    weight, [0, col_base], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                )
                w1: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[1], pl.Mem.Mat] = pl.load(
                    weight, [256, col_base], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                )
                w2: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[2], pl.Mem.Mat] = pl.load(
                    weight, [2 * 256, col_base], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                )
                w3: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[3], pl.Mem.Mat] = pl.load(
                    weight, [3 * 256, col_base], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                )
                # Prefetch the next N panel while the current K strip is in flight.
                for panel in pl.unroll(4):
                    col = col_base + panel * 256
                    next_col = col + 256
                    next_scale = scale_b
                    w = w0
                    a0: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("qb_a0"), pl.Mem.Left] = pl.tile.extract(
                        activation, 0, 0, [128, 128], target_memory=pl.Mem.Left,
                    )
                    b0: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("qb_b0"), pl.Mem.Right] = pl.tile.extract(
                        w, 0, 0, [128, 256], target_memory=pl.Mem.Right,
                    )
                    sa0: pl.Tile[[128, 4], pl.FP8E8M0, pl.MemRef("qb_sa0"), pl.Mem.LeftScale] = pl.tile.extract(
                        scale_a, 0, 0, [128, 4], target_memory=pl.Mem.LeftScale,
                    )
                    sb0: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("qb_sb0"), pl.Mem.RightScale] = pl.tile.extract(
                        scale_b, 0, 0, [4, 256], target_memory=pl.Mem.RightScale,
                    )
                    a1: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("qb_a3"), pl.Mem.Left] = pl.tile.extract(
                        activation, 0, 128, [128, 128], target_memory=pl.Mem.Left,
                    )
                    b1: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("qb_b1"), pl.Mem.Right] = pl.tile.extract(
                        w, 128, 0, [128, 256], target_memory=pl.Mem.Right,
                    )
                    sa1: pl.Tile[[128, 4], pl.FP8E8M0, pl.MemRef("qb_sa3"), pl.Mem.LeftScale] = pl.tile.extract(
                        scale_a, 0, 4, [128, 4], target_memory=pl.Mem.LeftScale,
                    )
                    sb1: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("qb_sb1"), pl.Mem.RightScale] = pl.tile.extract(
                        scale_b, 4, 0, [4, 256], target_memory=pl.Mem.RightScale,
                    )
                    acc: pl.Tile[[128, 256], pl.FP32, pl.MemRef("qb_acc", slots=2)[panel % 2], pl.Mem.Acc] = pl.matmul_mx(a0, sa0, b0, sb0)
                    acc = pl.matmul_mx_acc(acc, a1, sa1, b1, sb1)
                    w4: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[panel % 4], pl.Mem.Mat] = pl.load(
                        weight, [4 * 256, col], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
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
                        a0: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("qb_a1"), pl.Mem.Left] = pl.tile.extract(
                            activation, 0, (2 * pair + 0) * 128, [128, 128], target_memory=pl.Mem.Left,
                        )
                        b0: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("qb_b0"), pl.Mem.Right] = pl.tile.extract(
                            w, 0, 0, [128, 256], target_memory=pl.Mem.Right,
                        )
                        sa0: pl.Tile[[128, 4], pl.FP8E8M0, pl.MemRef("qb_sa1"), pl.Mem.LeftScale] = pl.tile.extract(
                            scale_a, 0, (2 * pair + 0) * 4, [128, 4], target_memory=pl.Mem.LeftScale,
                        )
                        sb0: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("qb_sb0"), pl.Mem.RightScale] = pl.tile.extract(
                            scale_b, (2 * pair + 0) * 4, 0, [4, 256], target_memory=pl.Mem.RightScale,
                        )
                        a1: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("qb_a2"), pl.Mem.Left] = pl.tile.extract(
                            activation, 0, (2 * pair + 1) * 128, [128, 128], target_memory=pl.Mem.Left,
                        )
                        b1: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("qb_b1"), pl.Mem.Right] = pl.tile.extract(
                            w, 128, 0, [128, 256], target_memory=pl.Mem.Right,
                        )
                        sa1: pl.Tile[[128, 4], pl.FP8E8M0, pl.MemRef("qb_sa2"), pl.Mem.LeftScale] = pl.tile.extract(
                            scale_a, 0, (2 * pair + 1) * 4, [128, 4], target_memory=pl.Mem.LeftScale,
                        )
                        sb1: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("qb_sb1"), pl.Mem.RightScale] = pl.tile.extract(
                            scale_b, (2 * pair + 1) * 4, 0, [4, 256], target_memory=pl.Mem.RightScale,
                        )
                        acc = pl.matmul_mx_acc(acc, a0, sa0, b0, sb0)
                        acc = pl.matmul_mx_acc(acc, a1, sa1, b1, sb1)
                        if panel < 3:
                            if pair == 1:
                                w0: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[(panel + 1) % 4], pl.Mem.Mat] = pl.load(
                                    weight, [0 * 256, next_col], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                                )
                            elif pair == 2:
                                w1: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[(panel + 2) % 4], pl.Mem.Mat] = pl.load(
                                    weight, [1 * 256, next_col], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                                )
                                band = pl.tensor.view(b_packed, [16, 640], offsets=[next_col // 16, 0])
                                scale_view_b = pl.tensor.view(band, [40, 256], layout=pl.MX_B_NN)
                                next_scale = pl.load(scale_view_b, [0, 0], [40, 256], target_memory=pl.Mem.Mat)
                            elif pair == 3:
                                w2: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[(panel + 3) % 4], pl.Mem.Mat] = pl.load(
                                    weight, [2 * 256, next_col], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                                )
                            else:
                                w3: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("qb_w", slots=4)[(panel + 4) % 4], pl.Mem.Mat] = pl.load(
                                    weight, [3 * 256, next_col], [256, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.DEFAULT,
                                )
                    output = pl.store(acc, [row_start + row, col], output, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                    scale_b = next_scale
    return output


@pl.jit.inline(auto_scope=False)
def _qb_tiled_projection(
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
):
    """Project the full M/N grid with strided N tiles assigned to each row lane."""
    weight: pl.Tensor[[Q_LORA, packed_weight.shape[1]], pl.FP8E4M3FN, pl.NZ] = packed_weight[:, :]
    scale_width = Q_LORA // 32
    scale_rows = pl.tensor.dim(activation_scale, 1) // scale_width
    scale_matrix = pl.reshape(activation_scale, [scale_rows, scale_width])
    b_bands = weight_scale.shape[1] // 16
    b_packed = pl.tensor.view(weight_scale, [b_bands, 16 * scale_width], layout=pl.ND)
    # Reuse K0 and K1 across N panels in slots 0 and 3. Stream K2..K9 through slots 1 and 2.
    capacity = pl.tensor.dim(payload, 0)
    row_tiles = (rows + M_TILE - 1) // M_TILE
    n_tiles = width // N_TILE
    tasks = row_tiles * n_tiles
    workers = pl.max(1, pl.min(tasks, pl.min(max_workers, pl.system.available_cluster_count())))
    lanes = workers
    if row_tiles > 1:
        lanes = pl.max(workers // row_tiles // 2 * 2, 2)
    base_waves = n_tiles // lanes
    extra_lanes = n_tiles % lanes
    for worker in pl.spmd(workers, name_hint="proj_q_b", sync_start=False):
        for task in pl.range(worker, row_tiles * lanes, workers):
            row = 0
            n_lane = worker
            if row_tiles > 1:
                row = task // lanes * M_TILE
                n_lane = task % lanes
            # The NZ view needs an explicit nonnegative bound after the lane selection.
            n_lane = pl.max(0, n_lane)
            valid_rows = pl.min(M_TILE, rows - row)
            load_rows = pl.min(M_TILE, capacity - row)
            full_a = pl.load(payload, [row, 0], [M_TILE, Q_LORA], valid_shape=[load_rows, Q_LORA], target_memory=pl.Mem.Mat)
            full_a = pl.set_validshape(full_a, M_TILE, Q_LORA)
            packed = pl.tensor.view(scale_matrix, [M_TILE, scale_width], offsets=[row, 0])
            sa = pl.tensor.view(packed, [M_TILE, scale_width], layout=pl.MX_A_ZZ)
            sa_full = pl.load(sa, [0, 0], [M_TILE, scale_width], valid_shape=[load_rows, scale_width], target_memory=pl.Mem.Mat)
            sa_full = pl.set_validshape(sa_full, M_TILE, scale_width)
            n_stride = pl.max(lanes, 1)
            waves = base_waves
            if n_lane < extra_lanes:
                waves = base_waves + 1
            for wave in pl.range((waves + 3) // 4):
                if wave * 4 + 3 < waves:
                    col_g0 = (n_lane + (wave * 4 + 0) * n_stride) * N_TILE
                    col_g1 = (n_lane + (wave * 4 + 1) * n_stride) * N_TILE
                    col_g2 = (n_lane + (wave * 4 + 2) * n_stride) * N_TILE
                    col_g3 = (n_lane + (wave * 4 + 3) * n_stride) * N_TILE
                    sb_bytes_g0 = pl.tensor.view(b_packed, [N_TILE // 16, 16 * scale_width], offsets=[col_g0 // 16, 0])
                    sb_view_g0 = pl.tensor.view(sb_bytes_g0, [scale_width, N_TILE], layout=pl.MX_B_NN)
                    sb_full_g0 = pl.load(sb_view_g0, [0, 0], [scale_width, N_TILE], target_memory=pl.Mem.Mat)
                    b_pre_0_g0: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [0, col_g0], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    b_pre_1_g0: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [(2 * K_TILE), col_g0], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    b_next_0_g0: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[2], pl.Mem.Mat] = pl.load(weight, [2 * (2 * K_TILE), col_g0], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    b_next_1_g0: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[3], pl.Mem.Mat] = pl.load(weight, [3 * (2 * K_TILE), col_g0], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_0_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[0], pl.Mem.Left] = pl.tile.extract(full_a, 0, 0, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_0_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_0_g0, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_0_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[0], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 0, [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_0_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 0, 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[0], pl.Mem.Acc] = pl.matmul_mx(a_l0_0_g0, sa_l0_0_g0, b_l0_0_g0, sb_l0_0_g0)
                    a_l0_1_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_1_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_0_g0, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_1_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_1_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_1_g0, sa_l0_1_g0, b_l0_1_g0, sb_l0_1_g0)
                    b_next_2_g0: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [4 * (2 * K_TILE), col_g0], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_2_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 2 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_2_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_1_g0, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_2_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 2 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_2_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 2 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_2_g0, sa_l0_2_g0, b_l0_2_g0, sb_l0_2_g0)
                    a_l0_3_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 3 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_3_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_1_g0, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_3_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 3 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_3_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 3 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_3_g0, sa_l0_3_g0, b_l0_3_g0, sb_l0_3_g0)
                    b_pre_0_g1: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [0, col_g1], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_4_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 4 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_4_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_0_g0, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_4_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 4 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_4_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 4 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_4_g0, sa_l0_4_g0, b_l0_4_g0, sb_l0_4_g0)
                    a_l0_5_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 5 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_5_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_0_g0, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_5_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 5 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_5_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 5 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_5_g0, sa_l0_5_g0, b_l0_5_g0, sb_l0_5_g0)
                    b_pre_1_g1: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[2], pl.Mem.Mat] = pl.load(weight, [(2 * K_TILE), col_g1], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    sb_bytes_g1 = pl.tensor.view(b_packed, [N_TILE // 16, 16 * scale_width], offsets=[col_g1 // 16, 0])
                    sb_view_g1 = pl.tensor.view(sb_bytes_g1, [scale_width, N_TILE], layout=pl.MX_B_NN)
                    sb_full_g1 = pl.load(sb_view_g1, [0, 0], [scale_width, N_TILE], target_memory=pl.Mem.Mat)
                    a_l0_6_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 6 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_6_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_1_g0, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_6_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 6 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_6_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 6 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_6_g0, sa_l0_6_g0, b_l0_6_g0, sb_l0_6_g0)
                    a_l0_7_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 7 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_7_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_1_g0, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_7_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 7 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_7_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 7 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_7_g0, sa_l0_7_g0, b_l0_7_g0, sb_l0_7_g0)
                    b_next_0_g1: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[3], pl.Mem.Mat] = pl.load(weight, [2 * (2 * K_TILE), col_g1], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_8_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 8 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_8_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_2_g0, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_8_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 8 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_8_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 8 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_8_g0, sa_l0_8_g0, b_l0_8_g0, sb_l0_8_g0)
                    a_l0_9_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 9 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_9_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_2_g0, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_9_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 9 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_9_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 9 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_9_g0, sa_l0_9_g0, b_l0_9_g0, sb_l0_9_g0)
                    b_next_1_g1: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [3 * (2 * K_TILE), col_g1], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    valid_acc = pl.set_validshape(acc_g0, valid_rows, N_TILE)
                    output = pl.store(valid_acc, [row_start + row, col_g0], output)
                    a_l0_0_g1, sa_l0_0_g1 = a_l0_0_g0, sa_l0_0_g0
                    b_l0_0_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_0_g1, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sb_l0_0_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 0, 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[1], pl.Mem.Acc] = pl.matmul_mx(a_l0_0_g1, sa_l0_0_g1, b_l0_0_g1, sb_l0_0_g1)
                    a_l0_1_g1, sa_l0_1_g1 = a_l0_1_g0, sa_l0_1_g0
                    b_l0_1_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_0_g1, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sb_l0_1_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_1_g1, sa_l0_1_g1, b_l0_1_g1, sb_l0_1_g1)
                    b_next_2_g1: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [4 * (2 * K_TILE), col_g1], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_2_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 2 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_2_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_1_g1, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_2_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 2 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_2_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 2 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_2_g1, sa_l0_2_g1, b_l0_2_g1, sb_l0_2_g1)
                    a_l0_3_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 3 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_3_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_1_g1, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_3_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 3 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_3_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 3 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_3_g1, sa_l0_3_g1, b_l0_3_g1, sb_l0_3_g1)
                    b_pre_0_g2: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[2], pl.Mem.Mat] = pl.load(weight, [0, col_g2], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_4_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 4 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_4_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_0_g1, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_4_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 4 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_4_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 4 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_4_g1, sa_l0_4_g1, b_l0_4_g1, sb_l0_4_g1)
                    a_l0_5_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 5 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_5_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_0_g1, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_5_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 5 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_5_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 5 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_5_g1, sa_l0_5_g1, b_l0_5_g1, sb_l0_5_g1)
                    b_pre_1_g2: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[3], pl.Mem.Mat] = pl.load(weight, [(2 * K_TILE), col_g2], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    sb_bytes_g2 = pl.tensor.view(b_packed, [N_TILE // 16, 16 * scale_width], offsets=[col_g2 // 16, 0])
                    sb_view_g2 = pl.tensor.view(sb_bytes_g2, [scale_width, N_TILE], layout=pl.MX_B_NN)
                    sb_full_g2 = pl.load(sb_view_g2, [0, 0], [scale_width, N_TILE], target_memory=pl.Mem.Mat)
                    a_l0_6_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 6 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_6_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_1_g1, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_6_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 6 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_6_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 6 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_6_g1, sa_l0_6_g1, b_l0_6_g1, sb_l0_6_g1)
                    a_l0_7_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 7 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_7_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_1_g1, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_7_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 7 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_7_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 7 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_7_g1, sa_l0_7_g1, b_l0_7_g1, sb_l0_7_g1)
                    b_next_0_g2: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [2 * (2 * K_TILE), col_g2], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_8_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 8 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_8_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_2_g1, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_8_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 8 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_8_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 8 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_8_g1, sa_l0_8_g1, b_l0_8_g1, sb_l0_8_g1)
                    a_l0_9_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 9 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_9_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_2_g1, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_9_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 9 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_9_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 9 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_9_g1, sa_l0_9_g1, b_l0_9_g1, sb_l0_9_g1)
                    b_next_1_g2: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [3 * (2 * K_TILE), col_g2], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    valid_acc = pl.set_validshape(acc_g1, valid_rows, N_TILE)
                    output = pl.store(valid_acc, [row_start + row, col_g1], output)
                    a_l0_0_g2, sa_l0_0_g2 = a_l0_0_g0, sa_l0_0_g0
                    b_l0_0_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_0_g2, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sb_l0_0_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 0, 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[0], pl.Mem.Acc] = pl.matmul_mx(a_l0_0_g2, sa_l0_0_g2, b_l0_0_g2, sb_l0_0_g2)
                    a_l0_1_g2, sa_l0_1_g2 = a_l0_1_g0, sa_l0_1_g0
                    b_l0_1_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_0_g2, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sb_l0_1_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_1_g2, sa_l0_1_g2, b_l0_1_g2, sb_l0_1_g2)
                    b_next_2_g2: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[2], pl.Mem.Mat] = pl.load(weight, [4 * (2 * K_TILE), col_g2], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_2_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 2 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_2_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_1_g2, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_2_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 2 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_2_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 2 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_2_g2, sa_l0_2_g2, b_l0_2_g2, sb_l0_2_g2)
                    a_l0_3_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 3 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_3_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_1_g2, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_3_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 3 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_3_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 3 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_3_g2, sa_l0_3_g2, b_l0_3_g2, sb_l0_3_g2)
                    b_pre_0_g3: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[3], pl.Mem.Mat] = pl.load(weight, [0, col_g3], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_4_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 4 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_4_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_0_g2, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_4_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 4 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_4_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 4 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_4_g2, sa_l0_4_g2, b_l0_4_g2, sb_l0_4_g2)
                    a_l0_5_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 5 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_5_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_0_g2, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_5_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 5 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_5_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 5 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_5_g2, sa_l0_5_g2, b_l0_5_g2, sb_l0_5_g2)
                    b_pre_1_g3: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [(2 * K_TILE), col_g3], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    sb_bytes_g3 = pl.tensor.view(b_packed, [N_TILE // 16, 16 * scale_width], offsets=[col_g3 // 16, 0])
                    sb_view_g3 = pl.tensor.view(sb_bytes_g3, [scale_width, N_TILE], layout=pl.MX_B_NN)
                    sb_full_g3 = pl.load(sb_view_g3, [0, 0], [scale_width, N_TILE], target_memory=pl.Mem.Mat)
                    a_l0_6_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 6 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_6_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_1_g2, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_6_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 6 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_6_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 6 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_6_g2, sa_l0_6_g2, b_l0_6_g2, sb_l0_6_g2)
                    a_l0_7_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 7 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_7_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_1_g2, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_7_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 7 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_7_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 7 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_7_g2, sa_l0_7_g2, b_l0_7_g2, sb_l0_7_g2)
                    b_next_0_g3: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [2 * (2 * K_TILE), col_g3], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_8_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 8 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_8_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_2_g2, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_8_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 8 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_8_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 8 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_8_g2, sa_l0_8_g2, b_l0_8_g2, sb_l0_8_g2)
                    a_l0_9_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 9 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_9_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_2_g2, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_9_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 9 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_9_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 9 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_9_g2, sa_l0_9_g2, b_l0_9_g2, sb_l0_9_g2)
                    b_next_1_g3: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[2], pl.Mem.Mat] = pl.load(weight, [3 * (2 * K_TILE), col_g3], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    valid_acc = pl.set_validshape(acc_g2, valid_rows, N_TILE)
                    output = pl.store(valid_acc, [row_start + row, col_g2], output)
                    a_l0_0_g3, sa_l0_0_g3 = a_l0_0_g0, sa_l0_0_g0
                    b_l0_0_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_0_g3, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sb_l0_0_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 0, 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[1], pl.Mem.Acc] = pl.matmul_mx(a_l0_0_g3, sa_l0_0_g3, b_l0_0_g3, sb_l0_0_g3)
                    a_l0_1_g3, sa_l0_1_g3 = a_l0_1_g0, sa_l0_1_g0
                    b_l0_1_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_0_g3, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sb_l0_1_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_1_g3, sa_l0_1_g3, b_l0_1_g3, sb_l0_1_g3)
                    b_next_2_g3: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[3], pl.Mem.Mat] = pl.load(weight, [4 * (2 * K_TILE), col_g3], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_2_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 2 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_2_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_1_g3, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_2_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 2 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_2_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 2 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_2_g3, sa_l0_2_g3, b_l0_2_g3, sb_l0_2_g3)
                    a_l0_3_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 3 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_3_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_1_g3, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_3_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 3 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_3_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 3 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_3_g3, sa_l0_3_g3, b_l0_3_g3, sb_l0_3_g3)
                    a_l0_4_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 4 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_4_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_0_g3, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_4_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 4 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_4_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 4 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_4_g3, sa_l0_4_g3, b_l0_4_g3, sb_l0_4_g3)
                    a_l0_5_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 5 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_5_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_0_g3, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_5_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 5 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_5_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 5 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_5_g3, sa_l0_5_g3, b_l0_5_g3, sb_l0_5_g3)
                    a_l0_6_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 6 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_6_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_1_g3, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_6_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 6 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_6_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 6 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_6_g3, sa_l0_6_g3, b_l0_6_g3, sb_l0_6_g3)
                    a_l0_7_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 7 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_7_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_1_g3, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_7_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 7 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_7_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 7 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_7_g3, sa_l0_7_g3, b_l0_7_g3, sb_l0_7_g3)
                    a_l0_8_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 8 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_8_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_2_g3, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_8_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 8 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_8_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 8 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_8_g3, sa_l0_8_g3, b_l0_8_g3, sb_l0_8_g3)
                    a_l0_9_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(full_a, 0, 9 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_9_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_2_g3, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_9_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[4], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 9 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_9_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 9 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_9_g3, sa_l0_9_g3, b_l0_9_g3, sb_l0_9_g3)
                    valid_acc = pl.set_validshape(acc_g3, valid_rows, N_TILE)
                    output = pl.store(valid_acc, [row_start + row, col_g3], output)
                else:
                    for remainder in pl.range(4):
                        if wave * 4 + remainder < waves:
                            col_tail4 = (n_lane + (wave * 4 + remainder) * n_stride) * N_TILE
                            sb_bytes_tail4 = pl.tensor.view(b_packed, [N_TILE // 16, 16 * scale_width], offsets=[col_tail4 // 16, 0])
                            sb_view_tail4 = pl.tensor.view(sb_bytes_tail4, [scale_width, N_TILE], layout=pl.MX_B_NN)
                            sb_full_tail4 = pl.load(sb_view_tail4, [0, 0], [scale_width, N_TILE], target_memory=pl.Mem.Mat)
                            b_pre_0_tail4: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [0, col_tail4], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            b_pre_1_tail4: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [(2 * K_TILE), col_tail4], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            a_l0_0_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 0, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_0_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_0_tail4, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_0_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 0, [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_0_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 0, 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[0], pl.Mem.Acc] = pl.matmul_mx(a_l0_0_tail4, sa_l0_0_tail4, b_l0_0_tail4, sb_l0_0_tail4)
                            a_l0_1_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_1_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_0_tail4, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_1_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_1_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_1_tail4, sa_l0_1_tail4, b_l0_1_tail4, sb_l0_1_tail4)
                            b_next_0_tail4: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [2 * (2 * K_TILE), col_tail4], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            a_l0_2_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 2 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_2_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_1_tail4, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_2_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 2 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_2_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 2 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_2_tail4, sa_l0_2_tail4, b_l0_2_tail4, sb_l0_2_tail4)
                            a_l0_3_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, 3 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_3_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_1_tail4, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_3_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 3 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_3_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 3 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_3_tail4, sa_l0_3_tail4, b_l0_3_tail4, sb_l0_3_tail4)
                            b_next_1_tail4: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [3 * (2 * K_TILE), col_tail4], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            a_l0_4_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 4 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_4_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_0_tail4, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_4_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 4 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_4_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 4 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_4_tail4, sa_l0_4_tail4, b_l0_4_tail4, sb_l0_4_tail4)
                            a_l0_5_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, 5 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_5_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_0_tail4, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_5_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 5 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_5_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 5 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_5_tail4, sa_l0_5_tail4, b_l0_5_tail4, sb_l0_5_tail4)
                            b_next_2_tail4: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [4 * (2 * K_TILE), col_tail4], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            a_l0_6_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 6 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_6_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_1_tail4, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_6_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 6 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_6_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 6 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_6_tail4, sa_l0_6_tail4, b_l0_6_tail4, sb_l0_6_tail4)
                            a_l0_7_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, 7 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_7_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_1_tail4, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_7_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 7 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_7_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 7 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_7_tail4, sa_l0_7_tail4, b_l0_7_tail4, sb_l0_7_tail4)
                            a_l0_8_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 8 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_8_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_2_tail4, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_8_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 8 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_8_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 8 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_8_tail4, sa_l0_8_tail4, b_l0_8_tail4, sb_l0_8_tail4)
                            a_l0_9_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, 9 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_9_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_2_tail4, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_9_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 9 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_9_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 9 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_9_tail4, sa_l0_9_tail4, b_l0_9_tail4, sb_l0_9_tail4)
                            valid_acc = pl.set_validshape(acc_tail4, valid_rows, N_TILE)
                            output = pl.store(valid_acc, [row_start + row, col_tail4], output)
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
):
    """Project active tokens with full input tiles and distribute output tiles across the available AICs."""
    panel_k = 2 * k_tile
    groups = k_tile // 32
    scale_width = D // 32
    activation_bytes = pl.tensor.dim(scales, 1)
    a_bytes = pl.tensor.view(scales, [activation_bytes], layout=pl.ND)
    b_bytes = pl.tensor.view(wkv_scale, [scale_width * HEAD_DIM], layout=pl.ND)
    nz_weight: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN, pl.NZ] = wkv[:, :]
    columns = HEAD_DIM // n_tile
    tasks = ((tokens + m_tile - 1) // m_tile) * columns
    workers = pl.max(pl.min(tasks, pl.min(max_workers, pl.system.available_cluster_count())), 1)
    # Assign row-major tiles round-robin across the group.
    for worker in pl.spmd(workers, name_hint="proj_kv"):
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
            kv_projection = pl.store(valid, [row, col], kv_projection)
            # Finish this tile before loading the next tile into the same L1 banks.
            if task + pl.tile.get_block_num() < tasks:
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
        # Wait for the final output store before this worker returns.
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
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
    num_tokens: pl.Scalar[pl.INT32],
):
    payload.bind_dynamic(0, QA_INPUT_ROWS)
    scales.bind_dynamic(1, QA_SCALE_COLS)
    q_proj(
        payload, scales, wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
        query_latent, query, num_tokens,
        80, 64, 256, NATIVE_VALIDATION_WORKERS,
        80, Q_B_N_TILE, 128, NATIVE_VALIDATION_WORKERS,
    )
    kv_proj(
        payload, scales, wkv, wkv_scale, kv_projection, num_tokens,
        m_tile=PROJ_M_TILE, n_tile=KV_N_TILE, k_tile=256, max_workers=NATIVE_VALIDATION_WORKERS, prefetch_four_panels=True,
    )
    return query_latent, query, kv_projection


@pl.jit.extern(core_type="aiv", source=QKV_PROJ_SOURCE, include_dirs=INCLUDES)
def _qkv_proj_prepare(
    scales: pl.Tensor, native_scales: pl.Out[pl.Tensor],
    cos: pl.Tensor, sin: pl.Tensor, angles: pl.Out[pl.Tensor], rows: pl.Out[pl.Tensor],
    slots: pl.Tensor, native_slots: pl.Out[pl.Tensor], active: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="mixed", aic_source=QKV_PROJ_SOURCE,
               aiv_source=QKV_PROJ_SOURCE, dual_aiv_dispatch=True, include_dirs=INCLUDES)
def _qkv_proj(
    x: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, kv_norm: pl.Tensor,
    angles: pl.Tensor, rows: pl.Tensor, native_slots: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor],
    qkv: pl.Out[pl.Tensor], qa: pl.Out[pl.Tensor], qa_scales: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def qkv_proj(
    normalized: pl.Tensor, kv_norm: pl.Tensor,
    wqkv: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, slots: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor], num_tokens: pl.Scalar[pl.INT32],
    padded: pl.Scalar[pl.INDEX], query: pl.Out[pl.Tensor],
):
    """Project unrotated Q for FlashMLA and publish active window-cache rows."""
    tokens = pl.tensor.dim(normalized, 0)
    active = pl.max(0, pl.min(tokens, pl.cast(num_tokens, pl.INDEX)))
    payload, scales, _ = qkv_quant(normalized, num_tokens, row_tile=NATIVE_QKV_ROW_TILE)
    native_scales = pl.create_tensor([D // 64, padded], dtype=pl.INT16)
    angles = pl.create_tensor([padded, ROPE_DIM], dtype=pl.FP32)
    rows = pl.create_tensor([padded], dtype=pl.INT32)
    native_slots = pl.create_tensor([padded], dtype=pl.INT32)
    available_aivs = pl.system.available_aiv_count()
    prepare_workers = pl.min(padded // NATIVE_QKV_ROW_TILE, available_aivs)
    with pl.spmd(prepare_workers, name_hint="qkv_proj_prepare"):
        _qkv_proj_prepare(scales, native_scales, cos, sin, angles, rows, slots, native_slots, active)

    qkv = pl.create_tensor([padded, QKV_WIDTH], dtype=pl.BF16)
    qa = pl.create_tensor([padded, Q_LORA], dtype=pl.FP8E4M3FN)
    qa_scales = pl.create_tensor([padded, Q_LORA // 64], dtype=pl.INT16)

    clusters = pl.system.available_cluster_count()
    workers = pl.min(NATIVE_CORES, pl.min(clusters, available_aivs // 2))
    with pl.spmd(workers, sync_start=True, name_hint="qkv_proj"):
        _qkv_proj(
            payload, native_scales, wqkv, kv_norm, angles, rows, native_slots,
            window_cache, qkv, qa, qa_scales, query,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project normalized query latent and shared KV, then rotate their RoPE tails."""
    from quant import unpack_fp8_nz

    if wq_a.dtype == torch.float8_e4m3fn:
        wq_a = unpack_fp8_nz(wq_a)
    if wq_b.dtype == torch.float8_e4m3fn:
        wq_b = unpack_fp8_nz(wq_b)
    if wkv.dtype == torch.float8_e4m3fn:
        wkv = unpack_fp8_nz(wkv)

    def project(value, weight, scale, *, scale_alg=0):
        if sequential_query and scale is not None:
            return golden_gemm_bf16_via_mxfp8_to_bf16_sequential(value, weight, scale, scale_alg=scale_alg)
        return golden_mxfp8_linear_grouped_sum(value, weight, scale, scale_alg=scale_alg)

    if wq_a_scale is not None:
        projected = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(x, wq_a, wq_a_scale)
    else:
        projected = golden_mxfp8_linear_grouped_sum(x, wq_a, wq_a_scale)
    qr = golden_rms_norm(projected, q_norm_weight)
    head_dim = wkv.shape[-1]
    num_heads = wq_b.shape[-1] // head_dim
    q = project(qr, wq_b, wq_b_scale, scale_alg=qa_scale_alg).unflatten(-1, (num_heads, head_dim))
    kv = golden_rms_norm(project(x, wkv, wkv_scale), kv_norm_weight)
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


def pack_qkv_proj_banks(weights, *, index_source_layer_ids=()):
    """Pack rank-stacked decode weights in ordinary layer order and index-source order."""
    index_layers = tuple(index_source_layer_ids)
    ranks, layers = weights["wq_a"].shape[:2]
    ordinary_layers = [0] if layers == 1 else [layer for layer in range(layers) if layer not in index_layers]
    base_weights = {name: weights[name] for name in QKV_UNPACKED_INPUTS}
    base_weights["q_norm_weight"] = weights["q_norm_weight"].reshape(ranks, layers, Q_LORA)
    base_weights["wq_a_scale"] = weights["wq_a_scale"].reshape(ranks, layers, D // 32, Q_LORA)
    base_weights["wkv_scale"] = weights["wkv_scale"].reshape(ranks, layers, D // 32, HEAD_DIM)
    base_weights["wq_b_scale"] = weights["wq_b_scale"].reshape(ranks, layers, Q_LORA // 32, QUERY_WIDTH)
    device = weights["wq_a"].device
    ordinary = torch.empty((ranks, len(ordinary_layers), NATIVE_WEIGHT_BYTES), dtype=torch.uint8, device=device)
    banks = {"wqkv": ordinary}
    if index_layers:
        indexed = torch.empty((ranks, len(index_layers), NATIVE_INDEXED_WEIGHT_BYTES), dtype=torch.uint8, device=device)
        index_scale = weights["index_wq_b_scale"].reshape(ranks, len(index_layers), Q_LORA // 32, INDEX_QUERY_WIDTH)
        banks["wqkv_indexed"] = indexed
    for rank in range(ranks):
        for dest, layer in enumerate(ordinary_layers):
            layer_weights = {name: tensor[rank, layer] for name, tensor in base_weights.items()}
            ordinary[rank, dest].copy_(pack_qkv_proj_weights(**layer_weights))
        for source, layer in enumerate(index_layers):
            layer_weights = {name: tensor[rank, layer % layers] for name, tensor in base_weights.items()}
            indexed[rank, source].copy_(pack_qkv_proj_weights(
                **layer_weights, index_wq_b=weights["index_wq_b"][rank, source],
                index_wq_b_scale=index_scale[rank, source],
            ))
    return banks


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
            compare_fn={name: compare_qkv_output for name in outputs},
            config=config,
            compile_only=args.compile_only,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
