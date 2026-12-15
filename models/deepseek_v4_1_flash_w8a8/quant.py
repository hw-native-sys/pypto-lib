# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 device and host quantization, checkpoint layouts, and weight fixtures."""

import inspect

import pypto.language as pl
import torch
from config import FLASH as M
from config import SHARED_NZ_PANEL

K_TILE = 256
VEC_M_TILE = 8
PREFILL_QUANT_WORKERS = 48
QUANT_REDUCE_TILE = 1024
CHECKPOINT_COLUMNS = pl.dynamic("CHECKPOINT_QUANT_COLUMNS")
CHECKPOINT_ROWS = pl.dynamic("CHECKPOINT_QUANT_ROWS")
QUANT_SOURCE_ROWS = pl.dynamic("V41_QUANT_SOURCE_ROWS")
QUANT_PAYLOAD_ROWS = pl.dynamic("V41_QUANT_PAYLOAD_ROWS")
_TILE_RSQRT_HAS_HIGH_PRECISION = "high_precision" in inspect.signature(pl.tile.rsqrt).parameters

if _TILE_RSQRT_HAS_HIGH_PRECISION:
    @pl.jit.inline(auto_scope=False)
    def _tile_rsqrt_for_norm(
        value: pl.Tile[[VEC_M_TILE, 1], pl.FP32],
        scratch: pl.Tile[[VEC_M_TILE, 1], pl.FP32],
    ):
        return pl.tile.rsqrt(value, tmp=scratch, high_precision=True)
else:
    @pl.jit.inline(auto_scope=False)
    def _tile_rsqrt_for_norm(
        value: pl.Tile[[VEC_M_TILE, 1], pl.FP32],
        scratch: pl.Tile[[VEC_M_TILE, 1], pl.FP32],
    ):
        return pl.tile.rsqrt(value, tmp=scratch)


@pl.jit.inline(auto_scope=False)
def _checkpoint_codes(
    value: pl.Tile[[CHECKPOINT_ROWS, CHECKPOINT_COLUMNS], pl.FP32],
    denominator: pl.Tile[[CHECKPOINT_ROWS, 1], pl.FP32],
    inverse: pl.Tile[[CHECKPOINT_ROWS, 1], pl.FP32],
):
    """Resolve signed half-way cases against the original BF16 row peak."""
    magnitude = pl.abs(value)
    # Scale both sides of the midpoint comparison by a power of two to keep finite BF16 inputs in range.
    scaled_magnitude = pl.mul(magnitude, 127.0 / 128.0)
    estimate = pl.row_expand_mul(scaled_magnitude, inverse)
    floor_int = pl.cast(pl.minimum(estimate, 127.0), pl.INT32, mode="floor")
    lower = pl.cast(floor_int, pl.FP32)
    midpoint = pl.row_expand_mul(pl.add(lower, 0.5), denominator)
    # Nonnegative FP32 bit patterns are ordered. For an odd floor, include
    # equality at the midpoint so that an exact tie rounds to the even code.
    distance = pl.sub(pl.reinterpret_view(midpoint, pl.INT32), pl.reinterpret_view(scaled_magnitude, pl.INT32))
    odd = pl.sub(floor_int, pl.shls(pl.shrs(floor_int, 1), 1))
    round_up = pl.shrs(pl.sub(distance, odd), 31)
    nearest = pl.cast(pl.sub(floor_int, round_up), pl.FP32)
    signed = pl.tile.select(pl.tile.cmps(value, 0.0, cmp_type=2), pl.neg(nearest), nearest)
    encoded = pl.cast(signed, pl.INT8, mode="rint")
    return encoded


@pl.jit.inline(auto_scope=False)
def _encode_checkpoint_panel(
    source: pl.Tensor, payload: pl.Tensor, row: pl.Scalar[pl.INDEX],
    k0: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    denominator: pl.Tile[[8, 1], pl.FP32], inverse: pl.Tile[[8, 1], pl.FP32],
):
    raw = pl.load(source, [row, k0], [8, 256], valid_shape=[rows, 256])
    padded = pl.set_validshape(pl.fillpad(raw, pad_value=pl.PadValue.zero), 8, 256)
    value = pl.cast(padded, pl.FP32)
    encoded = _checkpoint_codes(value, denominator, inverse)
    pl.store(encoded, [row, k0], payload)


@pl.jit.inline(auto_scope=False)
def _encode_checkpoint_panel_2304(
    source: pl.Tensor, payload: pl.Tensor, row: pl.Scalar[pl.INDEX],
    k0: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    denominator: pl.Tile[[8, 1], pl.FP32], inverse: pl.Tile[[8, 1], pl.FP32],
):
    raw = pl.load(source, [row, k0], [8, 256], valid_shape=[rows, 256])
    padded = pl.set_validshape(pl.fillpad(raw, pad_value=pl.PadValue.zero), 8, 256)
    value = pl.cast(padded, pl.FP32)
    encoded = _checkpoint_codes(value, denominator, inverse)
    pl.store(encoded, [row, k0], payload)


@pl.jit.inline(auto_scope=False)
def _encode_checkpoint_panel_5120(
    source: pl.Tensor, payload: pl.Tensor, row: pl.Scalar[pl.INDEX],
    k0: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    denominator: pl.Tile[[8, 1], pl.FP32], inverse: pl.Tile[[8, 1], pl.FP32],
):
    raw = pl.load(source, [row, k0], [8, 256], valid_shape=[rows, 256])
    padded = pl.set_validshape(pl.fillpad(raw, pad_value=pl.PadValue.zero), 8, 256)
    value = pl.cast(padded, pl.FP32)
    encoded = _checkpoint_codes(value, denominator, inverse)
    pl.store(encoded, [row, k0], payload)


@pl.jit.inline(auto_scope=False)
def _quantize_cached_rows(
    source: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor, active: pl.Scalar[pl.INT32],
    capacity: pl.Scalar[pl.INDEX], width: pl.constexpr, checkpoint: pl.constexpr,
):
    """Keep complete input rows in UB for the peak and midpoint passes."""
    blocks = capacity // VEC_M_TILE
    if not checkpoint:
        blocks = (active + VEC_M_TILE - 1) // VEC_M_TILE
    workers = pl.min(pl.min(blocks, PREFILL_QUANT_WORKERS), pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="prefill_token_quantize_whole_row"):
        start = worker * blocks // workers
        end = (worker + 1) * blocks // workers
        for block in pl.pipeline(start, end, stage=2):
            row = block * VEC_M_TILE
            rows = pl.max(0, pl.min(VEC_M_TILE, active - row))
            raw = pl.load(source, [row, 0], [VEC_M_TILE, width], valid_shape=[rows, width])
            cached = pl.set_validshape(pl.fillpad(raw, pad_value=pl.PadValue.zero), VEC_M_TILE, width)
            fp = pl.cast(cached, pl.FP32)
            scratch = pl.create_tile([VEC_M_TILE, width], dtype=pl.FP32)
            maximum = pl.row_max(pl.abs(fp), tmp_tile=scratch)
            if checkpoint:
                factor = pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30)
                pl.store(factor, [row, 0], scales)
                denominator = pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0)
                inverse = pl.recip(denominator)
                for k0 in pl.range(0, width, 256):
                    part = pl.tile.slice(fp, [VEC_M_TILE, 256], [0, k0])
                    encoded = _checkpoint_codes(part, denominator, inverse)
                    pl.store(encoded, [row, k0], payload)
            else:
                row_peak = pl.reshape(maximum, [1, VEC_M_TILE])
                numerator = pl.tile.full([1, VEC_M_TILE], dtype=pl.FP32, value=127.0)
                inverse = pl.reshape(pl.div(numerator, pl.maximum(row_peak, 1e-30)), [VEC_M_TILE, 1])
                scale = pl.mul(maximum, 1.0 / 127.0)
                pl.store(pl.set_validshape(scale, rows, 1), [row, 0], scales)
                rounded = pl.cast(pl.row_expand_mul(fp, inverse), pl.INT32, mode="rint")
                codes = pl.cast(rounded, pl.INT8, mode="trunc")
                pl.store(pl.set_validshape(codes, rows, width), [row, 0], payload)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def _prefill_quant_params(maximum: pl.Tile[[VEC_M_TILE, 1], pl.FP32]):
    factor = pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30)
    divisor = pl.reshape(pl.maximum(maximum, 127e-30), [1, VEC_M_TILE])
    numerator = pl.tile.full([1, VEC_M_TILE], dtype=pl.FP32, value=127.0)
    multiplier = pl.div(numerator, divisor)
    # Preserve exact powers of two. Round other multipliers up for the peak/2 tie.
    bits = pl.reinterpret_view(multiplier, pl.INT32)
    exponent = pl.shls(pl.shrs(bits, 23), 23)
    bias = pl.minimum(pl.sub(bits, exponent), 1)
    biased = pl.reinterpret_view(pl.add(bits, bias), pl.FP32)
    return factor, pl.reshape(biased, [VEC_M_TILE, 1])


@pl.jit.inline(auto_scope=False)
def _quantize_prefill_rows(
    source: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    padded_rows: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
    panel_width: pl.constexpr,
):
    """Read BF16 activations once and encode from the cached row tile."""
    blocks = padded_rows // VEC_M_TILE
    workers = pl.min(pl.min(blocks, PREFILL_QUANT_WORKERS), pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="prefill_activation_quant"):
        begin = worker * blocks // workers
        end = (worker + 1) * blocks // workers
        for block in pl.range(begin, end):
            row = block * VEC_M_TILE
            valid = pl.max(0, pl.min(VEC_M_TILE, active - row))
            raw = pl.load(source, [row, 0], [VEC_M_TILE, width], valid_shape=[valid, width])
            padded = pl.fillpad(raw, pad_value=pl.PadValue.zero)
            cached = pl.set_validshape(padded, VEC_M_TILE, width)
            peak_bits = pl.tile.full([VEC_M_TILE, panel_width], dtype=pl.INT16, value=0)
            for col in pl.range(0, width, panel_width):
                panel = pl.tile.slice(cached, [VEC_M_TILE, panel_width], [0, col])
                panel_bits = pl.reinterpret_view(panel, pl.INT16)
                magnitude_bits = pl.ands(panel_bits, 32767)
                peak_bits = pl.maximum(peak_bits, magnitude_bits)
            peak_bf16 = pl.reinterpret_view(peak_bits, pl.BF16)
            peak = pl.cast(peak_bf16, pl.FP32)
            scratch = pl.create_tile([VEC_M_TILE, panel_width], dtype=pl.FP32)
            maximum = pl.row_max(peak, tmp_tile=scratch)
            factor, inverse = _prefill_quant_params(maximum)
            pl.store(factor, [row, 0], scales)
            for col in pl.range(0, width, panel_width):
                panel = pl.tile.slice(cached, [VEC_M_TILE, panel_width], [0, col])
                value = pl.cast(panel, pl.FP32)
                normalized = pl.row_expand_mul(value, inverse)
                # Round to integer before converting the exact codes through FP16.
                rounded = pl.cast(normalized, pl.INT16, mode="rint")
                exact_fp16 = pl.cast(rounded, pl.FP16, mode="rint")
                codes = pl.cast(exact_fp16, pl.INT8, mode="trunc")
                pl.store(codes, [row, col], payload)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def _quantize_prefill_rows_1280(
    source: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    padded_rows: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
    panel_width: pl.constexpr,
):
    """Encode 1280-wide projection rows with a dedicated static specialization."""
    blocks = padded_rows // VEC_M_TILE
    workers = pl.min(pl.min(blocks, PREFILL_QUANT_WORKERS), pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="prefill_activation_quant_1280"):
        begin = worker * blocks // workers
        end = (worker + 1) * blocks // workers
        for block in pl.range(begin, end):
            row = block * VEC_M_TILE
            valid = pl.max(0, pl.min(VEC_M_TILE, active - row))
            raw = pl.load(source, [row, 0], [VEC_M_TILE, width], valid_shape=[valid, width])
            padded = pl.fillpad(raw, pad_value=pl.PadValue.zero)
            cached = pl.set_validshape(padded, VEC_M_TILE, width)
            peak_bits = pl.tile.full([VEC_M_TILE, panel_width], dtype=pl.INT16, value=0)
            for col in pl.range(0, width, panel_width):
                panel = pl.tile.slice(cached, [VEC_M_TILE, panel_width], [0, col])
                panel_bits = pl.reinterpret_view(panel, pl.INT16)
                magnitude_bits = pl.ands(panel_bits, 32767)
                peak_bits = pl.maximum(peak_bits, magnitude_bits)
            peak_bf16 = pl.reinterpret_view(peak_bits, pl.BF16)
            peak = pl.cast(peak_bf16, pl.FP32)
            scratch = pl.create_tile([VEC_M_TILE, panel_width], dtype=pl.FP32)
            maximum = pl.row_max(peak, tmp_tile=scratch)
            factor, inverse = _prefill_quant_params(maximum)
            pl.store(factor, [row, 0], scales)
            for col in pl.range(0, width, panel_width):
                panel = pl.tile.slice(cached, [VEC_M_TILE, panel_width], [0, col])
                value = pl.cast(panel, pl.FP32)
                normalized = pl.row_expand_mul(value, inverse)
                rounded = pl.cast(normalized, pl.INT16, mode="rint")
                exact_fp16 = pl.cast(rounded, pl.FP16, mode="rint")
                codes = pl.cast(exact_fp16, pl.INT8, mode="trunc")
                pl.store(codes, [row, col], payload)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def _quantize_prefill_rows_5120(
    source: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    padded_rows: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
    panel_width: pl.constexpr,
):
    """Encode 5120-wide projection rows with a dedicated static specialization."""
    blocks = padded_rows // VEC_M_TILE
    workers = pl.min(pl.min(blocks, PREFILL_QUANT_WORKERS), pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="prefill_activation_quant_5120"):
        begin = worker * blocks // workers
        end = (worker + 1) * blocks // workers
        for block in pl.range(begin, end):
            row = block * VEC_M_TILE
            valid = pl.max(0, pl.min(VEC_M_TILE, active - row))
            raw = pl.load(source, [row, 0], [VEC_M_TILE, width], valid_shape=[valid, width])
            padded = pl.fillpad(raw, pad_value=pl.PadValue.zero)
            cached = pl.set_validshape(padded, VEC_M_TILE, width)
            peak_bits = pl.tile.full([VEC_M_TILE, panel_width], dtype=pl.INT16, value=0)
            for col in pl.range(0, width, panel_width):
                panel = pl.tile.slice(cached, [VEC_M_TILE, panel_width], [0, col])
                panel_bits = pl.reinterpret_view(panel, pl.INT16)
                magnitude_bits = pl.ands(panel_bits, 32767)
                peak_bits = pl.maximum(peak_bits, magnitude_bits)
            peak_bf16 = pl.reinterpret_view(peak_bits, pl.BF16)
            peak = pl.cast(peak_bf16, pl.FP32)
            scratch = pl.create_tile([VEC_M_TILE, panel_width], dtype=pl.FP32)
            maximum = pl.row_max(peak, tmp_tile=scratch)
            factor, inverse = _prefill_quant_params(maximum)
            pl.store(factor, [row, 0], scales)
            for col in pl.range(0, width, panel_width):
                panel = pl.tile.slice(cached, [VEC_M_TILE, panel_width], [0, col])
                value = pl.cast(panel, pl.FP32)
                normalized = pl.row_expand_mul(value, inverse)
                rounded = pl.cast(normalized, pl.INT16, mode="rint")
                exact_fp16 = pl.cast(rounded, pl.FP16, mode="rint")
                codes = pl.cast(exact_fp16, pl.INT8, mode="trunc")
                pl.store(codes, [row, col], payload)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def normalize_quantize_prefill_projection(
    source: pl.Tensor, weight: pl.Tensor, normalized: pl.Tensor,
    payload: pl.Tensor, scales: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32], padded_rows: pl.Scalar[pl.INDEX],
    width: pl.constexpr, eps: pl.constexpr,
):
    """Normalize Q-latent rows and quantize the rounded BF16 values in the same tile."""
    blocks = padded_rows // VEC_M_TILE
    workers = pl.min(pl.min(blocks, PREFILL_QUANT_WORKERS), pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="prefill_q_norm_quant"):
        gamma = pl.reshape(pl.cast(pl.load(weight, [0], [width]), pl.FP32), [1, width])
        begin = worker * blocks // workers
        end = (worker + 1) * blocks // workers
        for block in pl.range(begin, end):
            row = block * VEC_M_TILE
            rows = pl.max(0, pl.min(VEC_M_TILE, num_tokens - row))
            raw = pl.load(source, [row, 0], [VEC_M_TILE, width], valid_shape=[rows, width])
            padded = pl.fillpad(raw, pad_value=pl.PadValue.zero)
            value = pl.cast(pl.set_validshape(padded, VEC_M_TILE, width), pl.FP32)
            square = pl.mul(value, value)
            scratch = pl.create_tile([VEC_M_TILE, width], dtype=pl.FP32)
            total = pl.reshape(pl.row_sum(square, tmp_tile=scratch), [1, VEC_M_TILE])
            mean = pl.add(pl.mul(total, 1.0 / width), eps)
            rsqrt_scratch = pl.create_tile([1, VEC_M_TILE], dtype=pl.FP32)
            inv = pl.tile.rsqrt(mean, rsqrt_scratch, high_precision=True)
            scaled = pl.row_expand_mul(value, pl.reshape(inv, [VEC_M_TILE, 1]))
            weighted = pl.col_expand_mul(scaled, gamma)
            rounded = pl.cast(weighted, pl.BF16, mode="rint")
            pl.store(pl.set_validshape(rounded, rows, width), [row, 0], normalized)
            activation = pl.cast(rounded, pl.FP32)
            peak = pl.row_max(pl.abs(activation), tmp_tile=scratch)
            scale, inverse = _prefill_quant_params(peak)
            pl.store(scale, [row, 0], scales)
            quant = pl.row_expand_mul(activation, inverse)
            encoded = pl.cast(quant, pl.INT32, mode="rint")
            pl.store(pl.cast(encoded, pl.INT8, mode="trunc"), [row, 0], payload)
    return normalized, payload, scales


DECODE_QUANT_ENCODE_TILE = 256
DECODE_QUANT_REDUCE_TILE = 1024
DECODE_HIDDEN_WIDTH = pl.dynamic("DECODE_HIDDEN_WIDTH")
@pl.jit.inline(auto_scope=False)
def _quantize_decode_active_row(
    source: pl.Tensor,
    payload: pl.Tensor,
    scale: pl.Tensor,
    width: pl.constexpr,
):
    """Quantize only the live Decode row while preserving padded-row outputs."""
    encode_tiles = width // DECODE_QUANT_ENCODE_TILE
    encode_workers = pl.max(1, pl.min(encode_tiles, pl.system.available_aiv_count()))
    for encode_worker in pl.spmd(encode_workers, name_hint="quant_decode_active_row"):
        for panel in pl.range(encode_worker, encode_tiles, encode_workers):
            col = panel * DECODE_QUANT_ENCODE_TILE
            whole = pl.reshape(pl.load(source, [0, 0], [1, width]), [8, width // 8])
            fp32 = pl.cast(whole, pl.FP32)
            scratch = pl.create_tile([8, width // 8], dtype=pl.FP32)
            slice_peaks = pl.row_max(pl.abs(fp32), tmp_tile=scratch)
            zeros = pl.tile.full([8, 8], dtype=pl.FP32, value=0.0)
            maximum = pl.row_max(
                pl.col_expand_add(zeros, pl.reshape(slice_peaks, [1, 8])),
                tmp_tile=zeros,
            )
            if panel == 0:
                active_scale = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [1, 8])
                padding_scale = pl.tile.full([1, 8], dtype=pl.FP32, value=1e-30)
                lanes = pl.cast(pl.tile.arange(0, [1, 8], dtype=pl.INT32), pl.FP32)
                row_scales = pl.tile.select(pl.tile.cmps(lanes, 0.0, cmp_type=0), active_scale, padding_scale)
                pl.store(pl.reshape(row_scales, [8, 1]), [0, 0], scale)
                pl.store(pl.reshape(padding_scale, [8, 1]), [8, 0], scale)
            denominator = pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0)
            inverse = pl.recip(denominator)
            value = pl.cast(
                pl.reshape(pl.load(source, [0, col], [1, DECODE_QUANT_ENCODE_TILE]), [8, DECODE_QUANT_ENCODE_TILE // 8]),
                pl.FP32,
            )
            codes = _checkpoint_codes(value, denominator, inverse)
            pl.store(pl.reshape(codes, [1, DECODE_QUANT_ENCODE_TILE]), [0, col], payload)
            padding = pl.cast(
                pl.tile.full([8, DECODE_QUANT_ENCODE_TILE], dtype=pl.FP32, value=0.0),
                pl.INT8,
                mode="rint",
            )
            pl.store(pl.set_validshape(padding, 7, DECODE_QUANT_ENCODE_TILE), [1, col], payload)
            pl.store(padding, [8, col], payload)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def _quantize_decode_active_row_2304(
    source: pl.Tensor,
    payload: pl.Tensor,
    scale: pl.Tensor,
    width: pl.constexpr,
):
    """Quantize a 2304-wide Decode row with an independent static body."""
    encode_tiles = width // DECODE_QUANT_ENCODE_TILE
    encode_workers = pl.max(1, pl.min(encode_tiles, pl.system.available_aiv_count()))
    for encode_worker in pl.spmd(encode_workers, name_hint="quant_decode_active_row_2304"):
        for panel in pl.range(encode_worker, encode_tiles, encode_workers):
            col = panel * DECODE_QUANT_ENCODE_TILE
            whole = pl.reshape(pl.load(source, [0, 0], [1, width]), [8, width // 8])
            fp32 = pl.cast(whole, pl.FP32)
            scratch = pl.create_tile([8, width // 8], dtype=pl.FP32)
            slice_peaks = pl.row_max(pl.abs(fp32), tmp_tile=scratch)
            zeros = pl.tile.full([8, 8], dtype=pl.FP32, value=0.0)
            maximum = pl.row_max(
                pl.col_expand_add(zeros, pl.reshape(slice_peaks, [1, 8])),
                tmp_tile=zeros,
            )
            if panel == 0:
                active_scale = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [1, 8])
                padding_scale = pl.tile.full([1, 8], dtype=pl.FP32, value=1e-30)
                lanes = pl.cast(pl.tile.arange(0, [1, 8], dtype=pl.INT32), pl.FP32)
                row_scales = pl.tile.select(pl.tile.cmps(lanes, 0.0, cmp_type=0), active_scale, padding_scale)
                pl.store(pl.reshape(row_scales, [8, 1]), [0, 0], scale)
                pl.store(pl.reshape(padding_scale, [8, 1]), [8, 0], scale)
            denominator = pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0)
            inverse = pl.recip(denominator)
            value = pl.cast(
                pl.reshape(pl.load(source, [0, col], [1, DECODE_QUANT_ENCODE_TILE]), [8, DECODE_QUANT_ENCODE_TILE // 8]),
                pl.FP32,
            )
            codes = _checkpoint_codes(value, denominator, inverse)
            pl.store(pl.reshape(codes, [1, DECODE_QUANT_ENCODE_TILE]), [0, col], payload)
            padding = pl.cast(
                pl.tile.full([8, DECODE_QUANT_ENCODE_TILE], dtype=pl.FP32, value=0.0),
                pl.INT8,
                mode="rint",
            )
            pl.store(pl.set_validshape(padding, 7, DECODE_QUANT_ENCODE_TILE), [1, col], payload)
            pl.store(padding, [8, col], payload)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def _quantize_decode_wide_row(
    source: pl.Tensor[[QUANT_SOURCE_ROWS, M.hidden_size], pl.BF16],
    payload: pl.Tensor[[QUANT_PAYLOAD_ROWS, M.hidden_size], pl.INT8],
    scale: pl.Tensor[[QUANT_PAYLOAD_ROWS, 1], pl.FP32],
    width: pl.constexpr,
):
    """Encode two chunks of the active row and clear padding in one Vector task."""
    wide_tiles = 2 + width // DECODE_QUANT_REDUCE_TILE
    wide_workers = pl.max(1, pl.min(wide_tiles, pl.system.available_aiv_count()))
    for wide_worker in pl.spmd(wide_workers, name_hint="quant_decode_wide_row"):
        for worker in pl.range(wide_worker, wide_tiles, wide_workers):
            if worker < 2:
                raw = pl.load(source, [0, 0], [1, width])
                grouped = pl.reshape(raw, [8, width // 8])
                value = pl.cast(grouped, pl.FP32)
                absolute = pl.abs(value)
                scratch = pl.create_tile([8, width // 8], dtype=pl.FP32)
                peaks = pl.row_max(absolute, tmp_tile=scratch)
                zero = pl.tile.full([8, 8], dtype=pl.FP32, value=0.0)
                peak_tile = pl.col_expand_add(zero, pl.reshape(peaks, [1, 8]))
                maximum = pl.row_max(peak_tile, tmp_tile=zero)
                if worker == 0:
                    active = pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30)
                    inactive = pl.tile.full([1, 8], dtype=pl.FP32, value=1e-30)
                    lanes = pl.cast(pl.tile.arange(0, [1, 8], dtype=pl.INT32), pl.FP32)
                    active_lane = pl.tile.cmps(lanes, 0.0, cmp_type=0)
                    row_scales = pl.tile.select(active_lane, pl.reshape(active, [1, 8]), inactive)
                    pl.store(pl.reshape(row_scales, [8, 1]), [0, 0], scale)
                    pl.store(pl.reshape(inactive, [8, 1]), [8, 0], scale)

                denominator = pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0)
                inverse = pl.recip(denominator)
                column = worker * (width // 2)
                panel = pl.load(source, [0, column], [1, width // 2])
                panel_rows = pl.reshape(panel, [8, width // 16])
                activation = pl.cast(panel_rows, pl.FP32)
                encoded = _checkpoint_codes(activation, denominator, inverse)
                pl.store(pl.reshape(encoded, [1, width // 2]), [0, column], payload)
            else:
                column = (worker - 2) * DECODE_QUANT_REDUCE_TILE
                zeros = pl.tile.full([8, DECODE_QUANT_REDUCE_TILE], dtype=pl.FP32, value=0.0)
                padding = pl.cast(zeros, pl.INT8, mode="rint")
                leading = pl.set_validshape(padding, 7, DECODE_QUANT_REDUCE_TILE)
                pl.store(leading, [1, column], payload)
                pl.store(padding, [8, column], payload)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def _wide_decode_peak(row: pl.Tile[[1, DECODE_HIDDEN_WIDTH], pl.BF16], width: pl.constexpr):
    value = pl.cast(pl.reshape(row, [8, width // 8]), pl.FP32)
    scratch = pl.create_tile([8, width // 8], dtype=pl.FP32)
    peaks = pl.reshape(pl.row_max(pl.abs(value), tmp_tile=scratch), [1, 8])
    zero = pl.tile.full([8, 8], dtype=pl.FP32, value=0.0)
    return pl.row_max(pl.col_expand_add(zero, peaks), tmp_tile=zero)


@pl.jit.inline(auto_scope=False)
def _quantize_decode_wide_pair(
    source: pl.Tensor[[QUANT_SOURCE_ROWS, M.hidden_size], pl.BF16],
    payload: pl.Tensor[[QUANT_PAYLOAD_ROWS, M.hidden_size], pl.INT8],
    scale: pl.Tensor[[QUANT_PAYLOAD_ROWS, 1], pl.FP32],
    width: pl.constexpr,
):
    """Quantize two live rows and clear the rest of the 16-row slab."""
    pair_quant_tiles = 4 + width // DECODE_QUANT_ENCODE_TILE
    pair_quant_workers = pl.max(1, pl.min(pair_quant_tiles, pl.system.available_aiv_count()))
    for pair_quant_worker in pl.spmd(pair_quant_workers, name_hint="quant_fused_small_batch"):
        for worker in pl.range(pair_quant_worker, pair_quant_tiles, pair_quant_workers):
            if worker < 4:
                row = worker // 2
                col = (worker % 2) * (width // 2)
                full = pl.load(source, [row, 0], [1, width])
                maximum = _wide_decode_peak(full, width)
                if worker == 0:
                    inactive = pl.tile.full([1, 8], dtype=pl.FP32, value=1e-30)
                    lanes = pl.cast(pl.tile.arange(0, [1, 8], dtype=pl.INT32), pl.FP32)
                    peak0 = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [1, 8])
                    row_scales = pl.tile.select(pl.tile.cmps(lanes, 0.0, cmp_type=0), peak0, inactive)
                    second = pl.load(source, [1, 0], [1, width])
                    other = _wide_decode_peak(second, width)
                    peak1 = pl.reshape(pl.maximum(pl.mul(other, 1.0 / 127.0), 1e-30), [1, 8])
                    row_scales = pl.tile.select(pl.tile.cmps(lanes, 1.0, cmp_type=0), peak1, row_scales)
                    pl.store(pl.reshape(row_scales, [8, 1]), [0, 0], scale)
                    pl.store(pl.reshape(inactive, [8, 1]), [8, 0], scale)
                denominator = pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0)
                inverse = pl.recip(denominator)
                panel = pl.load(source, [row, col], [1, width // 2])
                value = pl.cast(pl.reshape(panel, [8, width // 16]), pl.FP32)
                encoded = _checkpoint_codes(value, denominator, inverse)
                pl.store(pl.reshape(encoded, [1, (width // 2)]), [row, col], payload)
            else:
                col = (worker - 4) * DECODE_QUANT_ENCODE_TILE
                zeros = pl.cast(pl.tile.full([8, DECODE_QUANT_ENCODE_TILE], dtype=pl.FP32, value=0.0),
                                pl.INT8, mode="rint")
                pl.store(pl.set_validshape(zeros, 6, DECODE_QUANT_ENCODE_TILE), [2, col], payload)
                pl.store(zeros, [8, col], payload)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def quantize_projection_activation(
    source: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], width: pl.constexpr, dense_query: pl.constexpr,
    prefill: pl.constexpr,
):
    """Quantize the resident A3 checkpoint's padded rows with ties-to-even rounding."""
    capacity = pl.tensor.dim(source, 0)
    padded_rows = (capacity + 15) // 16 * 16
    payload = pl.create_tensor([padded_rows, width], dtype=pl.INT8)
    scale = pl.create_tensor([padded_rows, 1], dtype=pl.FP32)
    if prefill and width == 2304:
        _quantize_prefill_rows(source, payload, scale, num_tokens, padded_rows, width, width)
    elif prefill and width == 5120:
        _quantize_prefill_rows_5120(source, payload, scale, num_tokens, padded_rows, width, 1280)
    elif prefill:
        _quantize_prefill_rows_1280(source, payload, scale, num_tokens, padded_rows, width, 1280)
    elif width == 2304:
        _quantize_projection_activation_into_2304(
            source, payload, scale, num_tokens, padded_rows, width, dense_query, prefill,
        )
    elif width == 5120:
        _quantize_projection_activation_into_5120(
            source, payload, scale, num_tokens, padded_rows, width, dense_query, prefill,
        )
    else:
        _quantize_projection_activation_into(source, payload, scale, num_tokens, padded_rows, width, dense_query, prefill)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def _quantize_projection_activation_into(
    source: pl.Tensor, payload: pl.Tensor, scale: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32], padded_rows: pl.Scalar[pl.INT32],
    width: pl.constexpr, dense_query: pl.constexpr, prefill: pl.constexpr,
):
    if prefill:
        if width == 2304:
            _quantize_prefill_rows(source, payload, scale, num_tokens, padded_rows, width, width)
        else:
            _quantize_prefill_rows_1280(source, payload, scale, num_tokens, padded_rows, width, 1280)
    elif num_tokens == 1 and padded_rows == 16:
        if width == 5120:
            _quantize_decode_wide_row(source, payload, scale, width)
        else:
            if width == 2304:
                _quantize_decode_active_row_2304(source, payload, scale, width)
            else:
                _quantize_decode_active_row(source, payload, scale, width)
    elif width == 5120 and num_tokens == 2 and padded_rows == 16:
        _quantize_decode_wide_pair(source, payload, scale, width)
    elif padded_rows <= 32:
        panels = (width + QUANT_REDUCE_TILE - 1) // QUANT_REDUCE_TILE
        partials = pl.create_tensor([padded_rows // 8 * panels, 8], dtype=pl.FP32)
        absmax_tiles = padded_rows // 8 * panels
        absmax_workers = pl.max(1, pl.min(absmax_tiles, pl.system.available_aiv_count()))
        with pl.spmd(absmax_workers, name_hint="quant_absmax") as partials_ready:
            absmax_worker = pl.tile.get_block_idx()
            for shard in pl.range(absmax_worker, absmax_tiles, absmax_workers):
                shard_row = shard // panels * 8
                shard_col = shard % panels * QUANT_REDUCE_TILE
                shard_rows = pl.max(0, pl.min(8, num_tokens - shard_row))
                shard_cols = pl.min(QUANT_REDUCE_TILE, width - shard_col)
                raw = pl.tile.load(source, [shard_row, shard_col], [8, QUANT_REDUCE_TILE], valid_shape=[shard_rows, shard_cols])
                padded = pl.set_validshape(pl.fillpad(raw, pad_value=pl.PadValue.zero), 8, QUANT_REDUCE_TILE)
                absolute = pl.abs(pl.cast(padded, pl.FP32))
                scratch = pl.create_tile([8, QUANT_REDUCE_TILE], dtype=pl.FP32)
                shard_max = pl.reshape(pl.row_max(absolute, tmp_tile=scratch), [1, 8])
                pl.tile.store(shard_max, [shard, 0], partials)
        tiles = padded_rows // 8 * (width // 256)
        workers = pl.min(tiles, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="quant_encode", deps=[partials_ready]):
            worker = pl.tile.get_block_idx()
            for block in pl.range(worker, tiles, workers):
                group = block // (width // 256)
                row = group * 8
                k0 = block % (width // 256) * 256
                rows = pl.max(0, pl.min(8, num_tokens - row))
                maximum = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                for panel in pl.range(panels):
                    local = pl.load(partials, [group * panels + panel, 0], [1, 8])
                    maximum = pl.maximum(maximum, local)
                if k0 == 0:
                    factor = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [8, 1])
                    pl.store(factor, [row, 0], scale)
                denominator = pl.reshape(pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0), [8, 1])
                inverse = pl.recip(denominator)
                _encode_checkpoint_panel(source, payload, row, k0, rows, denominator, inverse)
    elif dense_query and width == 1280:
        _quantize_cached_rows(source, payload, scale, num_tokens, padded_rows, width, True)
    else:
        workers = pl.max(1, pl.min(pl.system.available_aiv_count(), padded_rows // 8))
        for worker in pl.spmd(workers, name_hint="dynamic_int8_quant"):
            for row in pl.range(worker * 8, padded_rows, workers * 8):
                rows = pl.max(0, pl.min(8, num_tokens - row))
                maximum = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                for k0 in pl.range(0, width, QUANT_REDUCE_TILE):
                    cols = pl.min(QUANT_REDUCE_TILE, width - k0)
                    reduce_raw = pl.load(source, [row, k0], [8, QUANT_REDUCE_TILE], valid_shape=[rows, cols])
                    reduce_padded = pl.set_validshape(pl.fillpad(reduce_raw, pad_value=pl.PadValue.zero), 8, QUANT_REDUCE_TILE)
                    reduce_value = pl.cast(reduce_padded, pl.FP32)
                    tmp = pl.create_tile([8, QUANT_REDUCE_TILE], dtype=pl.FP32)
                    local_maximum = pl.reshape(pl.row_max(pl.abs(reduce_value), tmp_tile=tmp), [1, 8])
                    maximum = pl.maximum(maximum, local_maximum)
                factor = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [8, 1])
                scale = pl.store(factor, [row, 0], scale)
                denominator = pl.reshape(pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0), [8, 1])
                inverse = pl.recip(denominator)
                for k0 in pl.range(0, width, 256):
                    _encode_checkpoint_panel(source, payload, row, k0, rows, denominator, inverse)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def _quantize_projection_activation_into_2304(
    source: pl.Tensor, payload: pl.Tensor, scale: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32], padded_rows: pl.Scalar[pl.INT32],
    width: pl.constexpr, dense_query: pl.constexpr, prefill: pl.constexpr,
):
    """Quantize 2304-wide activations without sharing a shape-specialized body."""
    if prefill:
        _quantize_prefill_rows(source, payload, scale, num_tokens, padded_rows, width, width)
    elif num_tokens == 1 and padded_rows == 16:
        _quantize_decode_active_row_2304(source, payload, scale, width)
    elif padded_rows <= 32:
        panels = (width + QUANT_REDUCE_TILE - 1) // QUANT_REDUCE_TILE
        partials = pl.create_tensor([padded_rows // 8 * panels, 8], dtype=pl.FP32)
        absmax_tiles = padded_rows // 8 * panels
        absmax_workers = pl.max(1, pl.min(absmax_tiles, pl.system.available_aiv_count()))
        with pl.spmd(absmax_workers, name_hint="quant_absmax_2304") as partials_ready:
            absmax_worker = pl.tile.get_block_idx()
            for shard in pl.range(absmax_worker, absmax_tiles, absmax_workers):
                shard_row = shard // panels * 8
                shard_col = shard % panels * QUANT_REDUCE_TILE
                shard_rows = pl.max(0, pl.min(8, num_tokens - shard_row))
                shard_cols = pl.min(QUANT_REDUCE_TILE, width - shard_col)
                raw = pl.tile.load(source, [shard_row, shard_col], [8, QUANT_REDUCE_TILE], valid_shape=[shard_rows, shard_cols])
                padded = pl.set_validshape(pl.fillpad(raw, pad_value=pl.PadValue.zero), 8, QUANT_REDUCE_TILE)
                absolute = pl.abs(pl.cast(padded, pl.FP32))
                scratch = pl.create_tile([8, QUANT_REDUCE_TILE], dtype=pl.FP32)
                shard_max = pl.reshape(pl.row_max(absolute, tmp_tile=scratch), [1, 8])
                pl.tile.store(shard_max, [shard, 0], partials)
        tiles = padded_rows // 8 * (width // 256)
        workers = pl.min(tiles, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="quant_encode_2304", deps=[partials_ready]):
            worker = pl.tile.get_block_idx()
            for block in pl.range(worker, tiles, workers):
                group = block // (width // 256)
                row = group * 8
                k0 = block % (width // 256) * 256
                rows = pl.max(0, pl.min(8, num_tokens - row))
                maximum = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                for panel in pl.range(panels):
                    local = pl.load(partials, [group * panels + panel, 0], [1, 8])
                    maximum = pl.maximum(maximum, local)
                if k0 == 0:
                    factor = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [8, 1])
                    pl.store(factor, [row, 0], scale)
                denominator = pl.reshape(pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0), [8, 1])
                inverse = pl.recip(denominator)
                _encode_checkpoint_panel_2304(source, payload, row, k0, rows, denominator, inverse)
    elif dense_query:
        workers = pl.max(1, pl.min(pl.system.available_aiv_count(), padded_rows // 8))
        for worker in pl.spmd(workers, name_hint="dynamic_int8_quant_2304"):
            for row in pl.range(worker * 8, padded_rows, workers * 8):
                rows = pl.max(0, pl.min(8, num_tokens - row))
                maximum = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                for k0 in pl.range(0, width, QUANT_REDUCE_TILE):
                    cols = pl.min(QUANT_REDUCE_TILE, width - k0)
                    reduce_raw = pl.load(source, [row, k0], [8, QUANT_REDUCE_TILE], valid_shape=[rows, cols])
                    reduce_padded = pl.set_validshape(pl.fillpad(reduce_raw, pad_value=pl.PadValue.zero), 8, QUANT_REDUCE_TILE)
                    reduce_value = pl.cast(reduce_padded, pl.FP32)
                    tmp = pl.create_tile([8, QUANT_REDUCE_TILE], dtype=pl.FP32)
                    local_maximum = pl.reshape(pl.row_max(pl.abs(reduce_value), tmp_tile=tmp), [1, 8])
                    maximum = pl.maximum(maximum, local_maximum)
                factor = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [8, 1])
                scale = pl.store(factor, [row, 0], scale)
                denominator = pl.reshape(pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0), [8, 1])
                inverse = pl.recip(denominator)
                for k0 in pl.range(0, width, 256):
                    _encode_checkpoint_panel_2304(source, payload, row, k0, rows, denominator, inverse)
    else:
        workers = pl.max(1, pl.min(pl.system.available_aiv_count(), padded_rows // 8))
        for worker in pl.spmd(workers, name_hint="dynamic_int8_quant_2304"):
            for row in pl.range(worker * 8, padded_rows, workers * 8):
                rows = pl.max(0, pl.min(8, num_tokens - row))
                maximum = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                for k0 in pl.range(0, width, QUANT_REDUCE_TILE):
                    cols = pl.min(QUANT_REDUCE_TILE, width - k0)
                    reduce_raw = pl.load(source, [row, k0], [8, QUANT_REDUCE_TILE], valid_shape=[rows, cols])
                    reduce_padded = pl.set_validshape(pl.fillpad(reduce_raw, pad_value=pl.PadValue.zero), 8, QUANT_REDUCE_TILE)
                    reduce_value = pl.cast(reduce_padded, pl.FP32)
                    tmp = pl.create_tile([8, QUANT_REDUCE_TILE], dtype=pl.FP32)
                    local_maximum = pl.reshape(pl.row_max(pl.abs(reduce_value), tmp_tile=tmp), [1, 8])
                    maximum = pl.maximum(maximum, local_maximum)
                factor = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [8, 1])
                scale = pl.store(factor, [row, 0], scale)
                denominator = pl.reshape(pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0), [8, 1])
                inverse = pl.recip(denominator)
                for k0 in pl.range(0, width, 256):
                    _encode_checkpoint_panel_2304(source, payload, row, k0, rows, denominator, inverse)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def _quantize_projection_activation_into_5120(
    source: pl.Tensor[[QUANT_SOURCE_ROWS, M.hidden_size], pl.BF16],
    payload: pl.Tensor[[QUANT_PAYLOAD_ROWS, M.hidden_size], pl.INT8],
    scale: pl.Tensor[[QUANT_PAYLOAD_ROWS, 1], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32], padded_rows: pl.Scalar[pl.INT32],
    width: pl.constexpr, dense_query: pl.constexpr, prefill: pl.constexpr,
):
    """Quantize 5120-wide activations without sharing a shape-specialized body."""
    if prefill:
        _quantize_prefill_rows_5120(source, payload, scale, num_tokens, padded_rows, width, 1280)
    elif num_tokens == 1 and padded_rows == 16:
        _quantize_decode_wide_row(source, payload, scale, width)
    elif num_tokens == 2 and padded_rows == 16:
        _quantize_decode_wide_pair(source, payload, scale, width)
    elif padded_rows <= 32:
        panels = (width + QUANT_REDUCE_TILE - 1) // QUANT_REDUCE_TILE
        partials = pl.create_tensor([padded_rows // 8 * panels, 8], dtype=pl.FP32)
        absmax_tiles = padded_rows // 8 * panels
        absmax_workers = pl.max(1, pl.min(absmax_tiles, pl.system.available_aiv_count()))
        with pl.spmd(absmax_workers, name_hint="quant_absmax_5120") as partials_ready:
            absmax_worker = pl.tile.get_block_idx()
            for shard in pl.range(absmax_worker, absmax_tiles, absmax_workers):
                shard_row = shard // panels * 8
                shard_col = shard % panels * QUANT_REDUCE_TILE
                shard_rows = pl.max(0, pl.min(8, num_tokens - shard_row))
                shard_cols = pl.min(QUANT_REDUCE_TILE, width - shard_col)
                raw = pl.tile.load(source, [shard_row, shard_col], [8, QUANT_REDUCE_TILE], valid_shape=[shard_rows, shard_cols])
                padded = pl.set_validshape(pl.fillpad(raw, pad_value=pl.PadValue.zero), 8, QUANT_REDUCE_TILE)
                absolute = pl.abs(pl.cast(padded, pl.FP32))
                scratch = pl.create_tile([8, QUANT_REDUCE_TILE], dtype=pl.FP32)
                shard_max = pl.reshape(pl.row_max(absolute, tmp_tile=scratch), [1, 8])
                pl.tile.store(shard_max, [shard, 0], partials)
        tiles = padded_rows // 8 * (width // 256)
        workers = pl.min(tiles, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="quant_encode_5120", deps=[partials_ready]):
            worker = pl.tile.get_block_idx()
            for block in pl.range(worker, tiles, workers):
                group = block // (width // 256)
                row = group * 8
                k0 = block % (width // 256) * 256
                rows = pl.max(0, pl.min(8, num_tokens - row))
                maximum = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                for panel in pl.range(panels):
                    local = pl.load(partials, [group * panels + panel, 0], [1, 8])
                    maximum = pl.maximum(maximum, local)
                if k0 == 0:
                    factor = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [8, 1])
                    pl.store(factor, [row, 0], scale)
                denominator = pl.reshape(pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0), [8, 1])
                inverse = pl.recip(denominator)
                _encode_checkpoint_panel_5120(source, payload, row, k0, rows, denominator, inverse)
    else:
        workers = pl.max(1, pl.min(pl.system.available_aiv_count(), padded_rows // 8))
        for worker in pl.spmd(workers, name_hint="dynamic_int8_quant_5120"):
            for row in pl.range(worker * 8, padded_rows, workers * 8):
                rows = pl.max(0, pl.min(8, num_tokens - row))
                maximum = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                for k0 in pl.range(0, width, QUANT_REDUCE_TILE):
                    cols = pl.min(QUANT_REDUCE_TILE, width - k0)
                    reduce_raw = pl.load(source, [row, k0], [8, QUANT_REDUCE_TILE], valid_shape=[rows, cols])
                    reduce_padded = pl.set_validshape(pl.fillpad(reduce_raw, pad_value=pl.PadValue.zero), 8, QUANT_REDUCE_TILE)
                    reduce_value = pl.cast(reduce_padded, pl.FP32)
                    tmp = pl.create_tile([8, QUANT_REDUCE_TILE], dtype=pl.FP32)
                    local_maximum = pl.reshape(pl.row_max(pl.abs(reduce_value), tmp_tile=tmp), [1, 8])
                    maximum = pl.maximum(maximum, local_maximum)
                factor = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [8, 1])
                scale = pl.store(factor, [row, 0], scale)
                denominator = pl.reshape(pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0), [8, 1])
                inverse = pl.recip(denominator)
                for k0 in pl.range(0, width, 256):
                    _encode_checkpoint_panel_5120(source, payload, row, k0, rows, denominator, inverse)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def quantize_projection_activation_1280(
    source: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], dense_query: pl.constexpr, prefill: pl.constexpr,
):
    """Quantize the fixed 1280-wide projection without dispatcher specialization."""
    capacity = pl.tensor.dim(source, 0)
    padded_rows = (capacity + 15) // 16 * 16
    payload = pl.create_tensor([padded_rows, 1280], dtype=pl.INT8)
    scale = pl.create_tensor([padded_rows, 1], dtype=pl.FP32)
    if prefill:
        _quantize_prefill_rows_1280(source, payload, scale, num_tokens, padded_rows, 1280, 1280)
    else:
        _quantize_projection_activation_into(source, payload, scale, num_tokens, padded_rows, 1280, dense_query, False)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def quantize_projection_activation_2304(
    source: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], dense_query: pl.constexpr, prefill: pl.constexpr,
):
    """Quantize the fixed 2304-wide projection without dispatcher specialization."""
    capacity = pl.tensor.dim(source, 0)
    padded_rows = (capacity + 15) // 16 * 16
    payload = pl.create_tensor([padded_rows, 2304], dtype=pl.INT8)
    scale = pl.create_tensor([padded_rows, 1], dtype=pl.FP32)
    if prefill:
        _quantize_prefill_rows(source, payload, scale, num_tokens, padded_rows, 2304, 2304)
    else:
        _quantize_projection_activation_into_2304(source, payload, scale, num_tokens, padded_rows, 2304, dense_query, False)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def quantize_projection_activation_5120(
    source: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], dense_query: pl.constexpr, prefill: pl.constexpr,
):
    """Quantize the fixed 5120-wide projection without dispatcher specialization."""
    capacity = pl.tensor.dim(source, 0)
    padded_rows = (capacity + 15) // 16 * 16
    payload = pl.create_tensor([padded_rows, 5120], dtype=pl.INT8)
    scale = pl.create_tensor([padded_rows, 1], dtype=pl.FP32)
    if prefill:
        _quantize_prefill_rows_5120(source, payload, scale, num_tokens, padded_rows, 5120, 1280)
    else:
        _quantize_projection_activation_into_5120(source, payload, scale, num_tokens, padded_rows, 5120, dense_query, False)
    return payload, scale


@pl.jit.inline(auto_scope=False)
def _normalize_quantize_projection_row(
    source: pl.Tensor,
    norm_weight: pl.Tensor,
    normalized: pl.Tensor,
    payload: pl.Tensor,
    scale: pl.Tensor,
    blocks: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
    eps: pl.constexpr,
):
    """Normalize one Decode row, encode its full width and initialize the padding."""
    weight = pl.tensor.reshape(norm_weight, [1, width])
    quant_workers = pl.max(1, pl.min(pl.min(blocks, workers), pl.system.available_aiv_count()))
    for worker in pl.spmd(quant_workers, name_hint="decode_q_norm_quant_b1"):
        for block in pl.range(worker, blocks, quant_workers):
            row = block * VEC_M_TILE
            zero = pl.tile.full([VEC_M_TILE, width], dtype=pl.FP32, value=0.0)
            padding = pl.cast(zero, pl.INT8, mode="rint")
            if block == 0:
                raw = pl.load(source, [0, 0], [VEC_M_TILE, width], valid_shape=[1, width])
                padded = pl.fillpad(raw, pad_value=pl.PadValue.zero)
                valid = pl.set_validshape(padded, VEC_M_TILE, width)
                value = pl.cast(valid, pl.FP32)
                squares = pl.mul(value, value)
                scratch = pl.create_tile([VEC_M_TILE, width], dtype=pl.FP32)
                square_sum = pl.row_sum(squares, tmp_tile=scratch)
                mean = pl.mul(square_sum, 1.0 / width)
                argument = pl.add(mean, eps)
                rsqrt_scratch = pl.create_tile([VEC_M_TILE, 1], dtype=pl.FP32)
                inverse_rms = _tile_rsqrt_for_norm(argument, rsqrt_scratch)
                scaled = pl.row_expand_mul(value, inverse_rms)
                gamma = pl.cast(pl.load(weight, [0, 0], [1, width]), pl.FP32)
                weighted = pl.col_expand_mul(scaled, gamma)
                rounded = pl.cast(weighted, pl.BF16, mode="rint")
                pl.store(pl.set_validshape(rounded, 1, width), [0, 0], normalized)

                quantized = pl.cast(rounded, pl.FP32)
                absolute = pl.abs(quantized)
                maximum = pl.row_max(absolute, tmp_tile=scratch)
                factor = pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30)
                pl.store(factor, [0, 0], scale)

                denominator = pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0)
                first = pl.tile.read(denominator, [0, 0])
                lanes = pl.tile.full([VEC_M_TILE, VEC_M_TILE], dtype=pl.FP32, value=0.0)
                repeated = pl.add(lanes, first)
                broadcast = pl.row_max(repeated, tmp_tile=lanes)
                inverse = pl.recip(broadcast)
                live = pl.tile.slice(quantized, [1, width], [0, 0])
                chunks = pl.reshape(live, [VEC_M_TILE, width // VEC_M_TILE])
                encoded = _checkpoint_codes(chunks, broadcast, inverse)
                pl.store(pl.reshape(encoded, [1, width]), [0, 0], payload)
                pl.store(pl.set_validshape(padding, VEC_M_TILE - 1, width), [1, 0], payload)
            else:
                padding_scale = pl.tile.full([1, VEC_M_TILE], dtype=pl.FP32, value=1e-30)
                pl.store(pl.reshape(padding_scale, [VEC_M_TILE, 1]), [row, 0], scale)
                pl.store(padding, [row, 0], payload)
    return normalized, payload, scale


@pl.jit.inline(auto_scope=False)
def normalize_quantize_projection_activation(
    source: pl.Tensor,
    norm_weight: pl.Tensor,
    normalized: pl.Tensor,
    payload: pl.Tensor,
    scale: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    width: pl.constexpr,
    eps: pl.constexpr,
):
    """Apply BF16 RMSNorm and checkpoint INT8 quantization to projection rows."""
    capacity = pl.tensor.dim(source, 0)
    blocks = ((capacity + 15) // 16 * 16) // VEC_M_TILE
    workers = pl.min(blocks, pl.system.available_cluster_count())
    if width == 1280 and num_tokens == 1:
        _normalize_quantize_projection_row(
            source, norm_weight, normalized, payload, scale, blocks, workers, width, eps,
        )
    else:
        weight_row = pl.tensor.view(norm_weight, [1, width])
        for worker in pl.spmd(workers, name_hint="decode_norm_quant"):
            for block in pl.range(worker, blocks, workers):
                row = block * VEC_M_TILE
                rows = pl.max(0, pl.min(VEC_M_TILE, num_tokens - row))
                raw = pl.load(source, [row, 0], [VEC_M_TILE, width], valid_shape=[rows, width])
                padded = pl.set_validshape(pl.fillpad(raw, pad_value=pl.PadValue.zero), VEC_M_TILE, width)
                value = pl.cast(padded, pl.FP32)
                square = pl.mul(value, value)
                norm_scratch = pl.create_tile([VEC_M_TILE, width], dtype=pl.FP32)
                row_sum = pl.row_sum(square, tmp_tile=norm_scratch)
                mean = pl.mul(row_sum, 1.0 / width)
                rms_argument = pl.add(mean, eps)
                rsqrt_scratch = pl.create_tile([VEC_M_TILE, 1], dtype=pl.FP32)
                inverse_rms = _tile_rsqrt_for_norm(rms_argument, rsqrt_scratch)
                normalized_fp32 = pl.row_expand_mul(value, inverse_rms)
                gamma = pl.cast(pl.load(weight_row, [0, 0], [1, width]), pl.FP32)
                weighted = pl.col_expand_mul(normalized_fp32, gamma)
                normalized_bf16 = pl.cast(weighted, pl.BF16, mode="rint")
                normalized = pl.store(
                    pl.set_validshape(normalized_bf16, rows, width),
                    [row, 0],
                    normalized,
                )
                quantized_fp32 = pl.cast(normalized_bf16, pl.FP32)
                scratch = pl.create_tile([VEC_M_TILE, width], dtype=pl.FP32)
                maximum = pl.row_max(pl.abs(quantized_fp32), tmp_tile=scratch)
                factor = pl.reshape(pl.maximum(pl.mul(maximum, 1.0 / 127.0), 1e-30), [VEC_M_TILE, 1])
                pl.store(factor, [row, 0], scale)
                denominator = pl.reshape(pl.mul(pl.maximum(maximum, 127e-30), 1.0 / 128.0), [VEC_M_TILE, 1])
                inverse = pl.recip(denominator)
                for k0 in pl.range(0, width, K_TILE):
                    part = pl.tile.slice(quantized_fp32, [VEC_M_TILE, K_TILE], [0, k0])
                    encoded = _checkpoint_codes(part, denominator, inverse)
                    pl.store(encoded, [row, k0], payload)
    return normalized, payload, scale


@pl.jit.inline(auto_scope=False)
def quantize_activation(source: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], width: pl.constexpr):
    """Quantize A3 checkpoint activations using the matching width and row schedule."""
    return quantize_projection_activation_5120(source, num_tokens, True, False)


# model config
MX_GROUP = M.weight_block_size[0]

# tiling
QUANT_K_TILE = 256
QUANT_SCALE_TILE = QUANT_K_TILE // 32
CODE_ROWS_DYN = pl.dynamic("A3_CODE_ROWS_DYN")
CODE_COLS_DYN = pl.dynamic("A3_CODE_COLS_DYN")


FP4_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

# FP4 E2M1 nibble values encoded as FP8 E4M3FN bytes. The device kernel
# gathers two adjacent FP8 bytes from this table for every packed input byte.
FP4_E4M3_CODES = torch.tensor(
    [0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
     0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC],
    dtype=torch.int16,
)


def pack_bf16_nz(weight):
    """Pack the final BF16 matrix dimensions into 16 by 16 Cube fractals."""
    rows, columns = weight.shape[-2:]
    blocks = weight.reshape(-1, rows // 16, 16, columns // 16, 16)
    return blocks.permute(0, 3, 1, 2, 4).contiguous().reshape(weight.shape)


def unpack_bf16_nz(weight):
    """Recover the logical BF16 matrix for a CPU reference."""
    rows, columns = weight.shape[-2:]
    blocks = weight.reshape(-1, columns // 16, rows // 16, 16, 16)
    return blocks.permute(0, 2, 3, 1, 4).contiguous().reshape(weight.shape)


def pack_projection_int8_nz(weight):
    """Reorder the resident bytes without changing any quantized value."""
    rows, columns = weight.shape
    return weight.reshape(rows // 16, 16, columns // 32, 32).permute(2, 0, 1, 3).contiguous()


def pack_shared_gate_up(gate, up):
    """Interleave output-major gate and up panels in the resident NZ layout."""
    gate_panels = gate.reshape(-1, SHARED_NZ_PANEL, M.hidden_size)
    up_panels = up.reshape_as(gate_panels)
    paired = torch.stack((gate_panels, up_panels), dim=1).reshape(-1, M.hidden_size).t()
    return pack_projection_int8_nz(paired)


@pl.jit.inline(auto_scope=False)
def encode_fp8(
    value: pl.Tile[[CODE_ROWS_DYN, CODE_COLS_DYN], pl.FP32],
    rows: pl.constexpr,
    cols: pl.constexpr,
    integer_bits: pl.constexpr,
):
    """Encode finite FP32 values as saturated E4M3FN bytes with nearest-even rounding."""
    value = pl.reshape(value, [rows, cols])
    bits = pl.reinterpret_view(value, pl.INT32)
    if not integer_bits:
        sign_shifted = pl.cast(pl.shrs(bits, 24), pl.FP32)
        sign_bits = pl.ands(pl.cast(sign_shifted, pl.INT16, mode="rint"), 128)
    magnitude = pl.minimum(pl.abs(value), 448.0)
    absolute_bits = pl.reinterpret_view(magnitude, pl.INT32)
    if integer_bits:
        sign_integer = pl.mul(pl.shrs(bits, 31), -128)
        retained = pl.shrs(absolute_bits, 20)
        tie = pl.sub(retained, pl.shls(pl.shrs(retained, 1), 1))
    else:
        retained_fp32 = pl.cast(pl.shrs(absolute_bits, 20), pl.FP32)
        retained_i16 = pl.cast(retained_fp32, pl.INT16, mode="rint")
        tie_bits = pl.ands(retained_i16, 1)
        tie = pl.cast(pl.cast(tie_bits, pl.FP32), pl.INT32, mode="rint")
    rounded_bits = pl.add(pl.add(absolute_bits, 524287), tie)
    normal_codes = pl.sub(pl.shrs(rounded_bits, 20), 960)
    subnormal_value = pl.mul(magnitude, 512.0)
    subnormal_codes = pl.cast(subnormal_value, pl.INT32, mode="rint")
    predicate = pl.tile.cmps(magnitude, 0.015625, cmp_type=2)
    select_tmp = pl.create_tile([1, 16], dtype=pl.UINT32)
    codes = pl.tile.sel(predicate, subnormal_codes, normal_codes, select_tmp)
    saturated = pl.minimum(pl.maximum(codes, 0), 126)
    if integer_bits:
        signed_codes = pl.add(saturated, sign_integer)
    else:
        sign_fp32 = pl.cast(sign_bits, pl.FP32)
        sign_i32 = pl.cast(sign_fp32, pl.INT32, mode="rint")
        signed_codes = pl.add(saturated, sign_i32)
    signed = pl.sub(signed_codes, pl.mul(pl.shrs(signed_codes, 7), 256))
    return pl.reinterpret_view(pl.cast(signed, pl.INT8), pl.UINT8)


@pl.jit.inline(auto_scope=False)
def decode_fp8(payload: pl.Tile[[CODE_ROWS_DYN, CODE_COLS_DYN], pl.UINT8], rows: pl.constexpr, cols: pl.constexpr):
    """Decode E4M3FN bytes to exact BF16 values."""
    fixed = pl.reshape(payload, [rows, cols])
    signed_bytes = pl.reinterpret_view(fixed, pl.INT8)
    codes = pl.ands(pl.cast(pl.cast(signed_bytes, pl.FP16), pl.INT16, mode="rint"), 255)
    magnitude = pl.ands(codes, 127)
    exponent = pl.shrs(magnitude, 3)
    mantissa = pl.ands(magnitude, 7)
    factor_bits = pl.shls(pl.add(pl.cast(pl.cast(exponent, pl.FP32), pl.INT32, mode="rint"), 117), 23)
    factor = pl.reinterpret_view(factor_bits, pl.FP32)
    significand = pl.cast(pl.add(mantissa, 8), pl.FP32)
    normal = pl.mul(significand, factor)
    subnormal = pl.mul(pl.cast(mantissa, pl.FP32), 0.001953125)
    normal_mask = pl.cast(pl.minimum(exponent, 1), pl.FP32)
    normal = pl.mul(normal, normal_mask)
    subnormal_mask = pl.sub(pl.mul(normal_mask, -1.0), -1.0)
    subnormal = pl.mul(subnormal, subnormal_mask)
    value = pl.add(normal, subnormal)
    sign = pl.cast(pl.shrs(codes, 7), pl.FP32)
    signed_factor = pl.add(pl.mul(sign, -2.0), 1.0)
    return pl.cast(pl.mul(value, signed_factor), pl.BF16, mode="rint")


@pl.jit.inline(auto_scope=False)
def decode_scale(payload: pl.Tile[[CODE_ROWS_DYN, CODE_COLS_DYN], pl.UINT8], rows: pl.constexpr, cols: pl.constexpr):
    """Decode E8M0 bytes to FP32 powers of two."""
    fixed = pl.reshape(payload, [rows, cols])
    signed_bytes = pl.reinterpret_view(fixed, pl.INT8)
    widened = pl.ands(pl.cast(pl.cast(signed_bytes, pl.FP16), pl.INT16, mode="rint"), 255)
    codes = pl.cast(pl.cast(widened, pl.FP32), pl.INT32, mode="rint")
    normal_bits = pl.shls(pl.maximum(codes, 1), 23)
    normal = pl.reinterpret_view(normal_bits, pl.FP32, shape=[rows, cols])
    predicate = pl.tile.cmps(codes, 0, cmp_type=0)
    subnormal_bits = pl.tile.full([rows, cols], dtype=pl.INT32, value=4194304)
    subnormal = pl.reinterpret_view(subnormal_bits, pl.FP32, shape=[rows, cols])
    select_tmp = pl.create_tile([1, 16], dtype=pl.UINT32)
    return pl.tile.sel(predicate, subnormal, normal, select_tmp)


@pl.jit.inline(auto_scope=False)
def a3_a_scale(raw: pl.Tensor, rows: pl.constexpr, groups: pl.constexpr):
    """View logical A-side scale bytes in ND order."""
    return pl.reshape(raw, [rows, groups])


@pl.jit.inline(auto_scope=False)
def quantize_upward(source: pl.Tensor, rows: pl.constexpr, width: pl.constexpr):
    """Quantize SwiGLU rows to E4M3FN with upward group-32 E8M0 scales."""
    groups = pl.reshape(pl.cast(source, pl.FP32), [rows * (width // 32), 32])
    tmp = pl.create_tile([rows * (width // 32), 32], dtype=pl.FP32)
    maximum = pl.maximum(pl.row_max(pl.abs(groups), tmp_tile=tmp), 1e-4)
    bits = pl.reinterpret_view(pl.mul(maximum, 1.0 / 448.0), pl.INT32)
    exponent = pl.shrs(pl.add(bits, 8388607), 23)
    scale = pl.reinterpret_view(pl.shls(exponent, 23), pl.FP32)
    normalized = pl.row_expand_div(groups, scale)
    encoded = encode_fp8(normalized, rows * (width // 32), 32, integer_bits=False)
    payload = pl.reshape(encoded, [rows, width])
    signed = pl.sub(exponent, pl.mul(pl.shrs(exponent, 7), 256))
    codes = pl.reinterpret_view(pl.cast(signed, pl.INT8), pl.UINT8)
    return payload, pl.reshape(codes, [rows, width // 32])


@pl.jit.inline(auto_scope=False)
def encode_fp4(
    value: pl.Tile[[CODE_ROWS_DYN, CODE_COLS_DYN], pl.FP32],
    scale: pl.Tile[[CODE_ROWS_DYN, 1], pl.FP32],
    rows: pl.constexpr,
    cols: pl.constexpr,
):
    """Pack E2M1 pairs with nearest-even rounding against exact scaled midpoints."""
    value = pl.reshape(value, [rows, cols])
    scale = pl.reshape(scale, [rows, 1])
    magnitude = pl.abs(value)
    lanes = pl.tile.full([rows, cols], dtype=pl.FP32, value=1.0)
    delta0 = pl.sub(magnitude, pl.row_expand_mul(lanes, pl.mul(scale, 0.25)))
    delta1 = pl.sub(magnitude, pl.row_expand_mul(lanes, pl.mul(scale, 0.75)))
    delta2 = pl.sub(magnitude, pl.row_expand_mul(lanes, pl.mul(scale, 1.25)))
    delta3 = pl.sub(magnitude, pl.row_expand_mul(lanes, pl.mul(scale, 1.75)))
    delta4 = pl.sub(magnitude, pl.row_expand_mul(lanes, pl.mul(scale, 2.5)))
    delta5 = pl.sub(magnitude, pl.row_expand_mul(lanes, pl.mul(scale, 3.5)))
    delta6 = pl.sub(magnitude, pl.row_expand_mul(lanes, pl.mul(scale, 5.0)))
    step0 = pl.shrs(pl.sub(pl.reinterpret_view(delta0, pl.INT32), 1), 31)
    step1 = pl.shrs(pl.reinterpret_view(delta1, pl.INT32), 31)
    step2 = pl.shrs(pl.sub(pl.reinterpret_view(delta2, pl.INT32), 1), 31)
    step3 = pl.shrs(pl.reinterpret_view(delta3, pl.INT32), 31)
    step4 = pl.shrs(pl.sub(pl.reinterpret_view(delta4, pl.INT32), 1), 31)
    step5 = pl.shrs(pl.reinterpret_view(delta5, pl.INT32), 31)
    step6 = pl.shrs(pl.sub(pl.reinterpret_view(delta6, pl.INT32), 1), 31)
    lower = pl.add(pl.add(step0, step1), pl.add(step2, step3))
    upper = pl.add(pl.add(step4, step5), pl.add(step6, 7))
    index = pl.add(lower, upper)
    sign = pl.shrs(pl.reinterpret_view(value, pl.INT32), 31)
    codes = pl.reshape(pl.sub(index, pl.mul(sign, 8)), [1, rows * cols])
    low = pl.tile.gather_mask(codes, mask_pattern=pl.tile.MaskPattern.P0101, output_dtype=pl.INT32)
    high = pl.tile.gather_mask(codes, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
    packed = pl.add(low, pl.mul(high, 16))
    signed = pl.sub(packed, pl.mul(pl.shrs(packed, 7), 256))
    return pl.reinterpret_view(pl.cast(signed, pl.INT8), pl.UINT8)


@pl.jit.inline(auto_scope=False)
def fp4_bf16_bits(code: pl.Tile[[CODE_ROWS_DYN, CODE_COLS_DYN], pl.INT16]):
    """Map an E2M1 nibble to the corresponding BF16 sign, exponent and mantissa."""
    magnitude = pl.ands(code, 7)
    normal = pl.add(pl.shls(magnitude, 6), 0x3F00)
    small = pl.mul(pl.ands(magnitude, 1), 0x3F00)
    is_small = pl.tile.cmps(pl.cast(magnitude, pl.FP16), pl.const(2.0, pl.FP16), cmp_type=2)
    bits = pl.tile.select(is_small, small, normal)
    return pl.or_(bits, pl.shls(pl.ands(code, 8), 12))


@pl.jit.inline(auto_scope=False)
def decode_fp4(payload: pl.Tile[[CODE_ROWS_DYN, CODE_COLS_DYN], pl.UINT8], rows: pl.constexpr, width: pl.constexpr):
    """Unpack E2M1 nibble pairs into BF16 rows."""
    fixed = pl.reshape(payload, [rows, width // 2])
    signed_bytes = pl.reinterpret_view(fixed, pl.INT8)
    raw = pl.cast(pl.cast(signed_bytes, pl.FP16), pl.INT16, mode="rint")
    low_word = fp4_bf16_bits(raw)
    high_word = fp4_bf16_bits(pl.shrs(raw, 4))
    low_lanes = pl.tile.full([rows, width], dtype=pl.INT16, value=0)
    low_lanes = pl.tile.scatter_mask(low_lanes, low_word, mask_pattern=pl.tile.MaskPattern.P0101)
    high_lanes = pl.tile.full([rows, width], dtype=pl.INT16, value=0)
    high_lanes = pl.tile.scatter_mask(high_lanes, high_word, mask_pattern=pl.tile.MaskPattern.P1010)
    return pl.reinterpret_view(pl.or_(low_lanes, high_lanes), pl.BF16)


@pl.jit.inline(auto_scope=False)
def make_fp8_cache_table():
    """Prepare the FP32 bits for each signed E4M3FN byte."""
    codes = pl.tile.arange(-128, [1, 256], dtype=pl.INT32)
    signed = pl.cast(codes, pl.INT8, mode="trunc")
    payload = pl.reinterpret_view(signed, pl.UINT8)
    value = pl.cast(decode_fp8(payload, 1, 256), pl.FP32)
    return pl.reinterpret_view(value, pl.INT32)


@pl.jit.inline(auto_scope=False)
def decode_fp8_cache_values(
    payload: pl.Tile[[CODE_ROWS_DYN, CODE_COLS_DYN], pl.UINT8],
    table: pl.Tile[[1, 256], pl.INT32],
    rows: pl.constexpr,
    width: pl.constexpr,
):
    """Look up the E4M3FN bytes of a Prefill cache tile."""
    bytes_flat = pl.reshape(payload, [1, rows * width])
    signed = pl.reinterpret_view(bytes_flat, pl.INT8)
    offset = pl.add(pl.cast(signed, pl.FP16), 128.0)
    index = pl.cast(pl.cast(offset, pl.FP32), pl.INT32, mode="rint")
    scratch = pl.create_tile([1, rows * width], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    bits = pl.tile.gather(table, index, scratch)
    values = pl.reinterpret_view(bits, pl.FP32)
    return pl.reshape(values, [rows, width])


@pl.jit.inline(auto_scope=False)
def quantize_bf16_to_mxfp8(
    x: pl.Tensor,
    t0: pl.Scalar[pl.INT32],
    k0: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INT32],
    m_tile: pl.constexpr,
):
    """Quantize BF16 activation tiles to OCP E4M3FN and packed E8M0 scales."""
    source = pl.load(x, [t0, k0], [m_tile, QUANT_K_TILE], valid_shape=[rows, QUANT_K_TILE])
    source = pl.fillpad(source, pad_value=pl.PadValue.zero)
    source = pl.set_validshape(source, m_tile, QUANT_K_TILE)
    source_fp32 = pl.cast(source, pl.FP32)
    groups = pl.reshape(source_fp32, [m_tile * (QUANT_K_TILE // 32), 32])
    reduce_tmp = pl.create_tile([m_tile * (QUANT_K_TILE // 32), 32], dtype=pl.FP32)
    magnitude = pl.abs(groups)
    maximum = pl.row_max(magnitude, tmp_tile=reduce_tmp)
    bits = pl.reinterpret_view(maximum, pl.INT32)
    biased_exponent = pl.shrs(bits, 23)
    scale_exponent = pl.sub(biased_exponent, 8)
    exponent = pl.maximum(scale_exponent, 0)
    # Scale code zero has a zero reciprocal.
    negative_exponent = pl.mul(exponent, -1)
    reciprocal_exponent = pl.add(negative_exponent, 254)
    nonzero_exponent = pl.minimum(exponent, 1)
    reciprocal_code = pl.mul(reciprocal_exponent, nonzero_exponent)
    reciprocal_bits = pl.shls(reciprocal_code, 23)
    reciprocal = pl.reinterpret_view(reciprocal_bits, pl.FP32)
    normalized = pl.row_expand_mul(groups, reciprocal)
    normalized = pl.maximum(normalized, -448.0)
    normalized = pl.minimum(normalized, 448.0)
    payload_fp8 = encode_fp8(normalized, m_tile * (QUANT_K_TILE // 32), 32, integer_bits=False)
    payload = pl.reshape(payload_fp8, [m_tile, QUANT_K_TILE])
    sign_bit = pl.shrs(exponent, 7)
    sign_offset = pl.mul(sign_bit, 256)
    signed = pl.sub(exponent, sign_offset)
    signed_codes = pl.cast(signed, pl.INT8)
    codes = pl.reinterpret_view(signed_codes, pl.UINT8)
    flat = pl.reshape(codes, [1, m_tile * (QUANT_K_TILE // 32)])
    _pack_tmp = pl.create_tile([1, 96], dtype=pl.UINT8)
    packed = pl.reshape(flat, [m_tile, QUANT_SCALE_TILE])
    packed_scale = packed
    return payload, packed_scale


def decode_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """Decode UE8M0 storage codes into FP32 powers of two."""
    codes = scale.contiguous().view(torch.uint8)
    return torch.exp2(codes.to(torch.float32) - 127.0)


def encode_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """Encode positive FP32 powers of two as UE8M0 storage codes."""
    exponent = torch.round(torch.log2(scale.float())).clamp(-127, 128)
    return (exponent + 127).to(torch.uint8)


def pack_fp8_nz(weight: torch.Tensor) -> torch.Tensor:
    """Return the A3 logical ND carrier layout."""
    return weight.contiguous().view(torch.uint8)


def unpack_fp8_nz(weight: torch.Tensor) -> torch.Tensor:
    """Return the A3 logical ND carrier layout."""
    return weight.contiguous().view(torch.float8_e4m3fn)


def pack_mx_b_scale(scale: torch.Tensor) -> torch.Tensor:
    """Return the A3 logical ND carrier layout."""
    return scale.contiguous()


def unpack_mx_b_scale(scale: torch.Tensor) -> torch.Tensor:
    """Return the A3 logical ND carrier layout."""
    return scale.contiguous()


def _nearest_fp4_indices(values: torch.Tensor, *, round_to_even: bool = False) -> torch.Tensor:
    table = FP4_VALUES[:8].to(values.device)
    magnitude = values.abs().unsqueeze(-1)
    if round_to_even:
        order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=values.device)
        selected = (magnitude - table[order]).abs().argmin(dim=-1)
        index = order[selected].to(torch.uint8)
    else:
        boundaries = (table[:-1] + table[1:]) * 0.5
        absolute = magnitude.squeeze(-1)
        if torch.any(absolute > table[-1]):
            index = (magnitude - table).abs().argmin(dim=-1).to(torch.uint8)
        else:
            index = torch.bucketize(absolute, boundaries, out_int32=True).to(torch.uint8)
            index.masked_fill_(~torch.isfinite(absolute), 0)
    return index | (torch.signbit(values).to(torch.uint8) << 3)


def _pack_fp4(indices: torch.Tensor) -> torch.Tensor:
    if indices.shape[-1] % 2:
        raise ValueError("packed FP4 requires an even logical last dimension")
    pairs = indices.unflatten(-1, (-1, 2))
    return pairs[..., 0] | (pairs[..., 1] << 4)


def _unpack_fp4(payload: torch.Tensor) -> torch.Tensor:
    packed = payload.contiguous().view(torch.uint8)
    indices = torch.stack((packed & 0x0F, (packed >> 4) & 0x0F), dim=-1).flatten(-2)
    return FP4_VALUES.to(payload.device)[indices.to(torch.long)]


def quantize_mxfp4_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize output-major ``[..., N, K]`` weights to checkpoint MXFP4 carriers."""
    if weight.shape[-1] % MX_GROUP:
        raise ValueError("MXFP4 weights require K divisible by 32")
    grouped = weight.float().unflatten(-1, (-1, MX_GROUP))
    amax = grouped.abs().amax(dim=-1)
    exponent = torch.ceil(torch.log2((amax / 6.0).clamp_min(2.0**-127)))
    scale = torch.exp2(exponent.clamp(-127, 128))
    normalized = (grouped / scale.unsqueeze(-1)).clamp(-6.0, 6.0)
    payload = _pack_fp4(_nearest_fp4_indices(normalized).flatten(-2))
    return payload, encode_e8m0(scale)


def quantize_mxfp8_cache(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last dimension to E4M3 payload and group-32 BF16 scales."""
    if value.shape[-1] % MX_GROUP:
        raise ValueError("MXFP8 cache width must be divisible by 32")
    grouped = value.float().unflatten(-1, (-1, MX_GROUP))
    amax = grouped.abs().amax(dim=-1).clamp_min(1e-4)
    scale = (amax / 448.0).to(torch.bfloat16)
    payload = (grouped / scale.float().unsqueeze(-1)).clamp(-448.0, 448.0)
    return payload.flatten(-2).to(torch.float8_e4m3fn), scale


def dequantize_mxfp8_cache(payload: torch.Tensor, scale_bf16: torch.Tensor) -> torch.Tensor:
    """Decode an MXFP8 cache tensor whose groups lie on the last dimension."""
    scales = scale_bf16.float().repeat_interleave(MX_GROUP, dim=-1)
    return payload.float() * scales


def quantize_mxfp4_cache(
    value: torch.Tensor, group_size: int, scale_format: str, *, round_to_even: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last dimension to packed E2M1 with E4M3, E8M0 or BF16 scales."""
    if value.shape[-1] % group_size:
        raise ValueError(f"MXFP4 cache width must be divisible by {group_size}")
    grouped = value.float().unflatten(-1, (-1, group_size))
    amax = grouped.abs().amax(dim=-1)
    floor = 2.0**-126 if round_to_even and scale_format == "e8m0" else 2.0**-9
    raw_scale = (amax / 6.0).clamp_min(floor)
    if scale_format == "e8m0":
        exponent = torch.ceil(torch.log2(raw_scale)).clamp(-127, 128)
        scale_value = torch.exp2(exponent)
        stored_scale = encode_e8m0(scale_value)
    elif scale_format == "e4m3":
        stored_scale = raw_scale.clamp(max=448.0).to(torch.float8_e4m3fn)
        scale_value = stored_scale.float()
    elif scale_format == "bf16":
        stored_scale = raw_scale.to(torch.bfloat16)
        scale_value = stored_scale.float()
    else:
        raise ValueError(f"unsupported MXFP4 cache scale format {scale_format!r}")
    normalized = (grouped / scale_value.unsqueeze(-1)).clamp(-6.0, 6.0)
    payload = _pack_fp4(_nearest_fp4_indices(normalized, round_to_even=round_to_even).flatten(-2))
    return payload, stored_scale


def dequantize_mxfp4_cache(
    payload: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    scale_format: str,
) -> torch.Tensor:
    """Decode a packed E2M1 cache tensor with last-dimension MX groups."""
    if scale_format == "e8m0":
        scale_value = decode_e8m0(scale)
    elif scale_format in ("e4m3", "bf16"):
        scale_value = scale.float()
    else:
        raise ValueError(f"unsupported MXFP4 cache scale format {scale_format!r}")
    scales = scale_value.repeat_interleave(group_size, dim=-1)
    return _unpack_fp4(payload) * scales


def _quantize_mxfp8_activation(
    x: torch.Tensor, *, scale_alg: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    *leading, width = x.shape
    if width % MX_GROUP:
        raise ValueError("MXFP8 activations require the last dimension to be divisible by 32")
    grouped = x.float().reshape(*leading, width // MX_GROUP, MX_GROUP)
    amax = grouped.abs().amax(dim=-1)
    if scale_alg == 0:
        # npu_dynamic_mx_quant defaults to OCP: floor(log2(amax)) - 8.
        codes = _ocp_e8m0_codes_from_amax(amax)
        scale = decode_e8m0(codes)
        reciprocal = torch.where(codes > 0, torch.exp2(127.0 - codes.float()), 0.0)
        normalized = grouped * reciprocal.unsqueeze(-1)
    elif scale_alg == 1:
        scale = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-4) / 448.0)))
        normalized = grouped / scale.unsqueeze(-1)
    else:
        raise ValueError("MXFP8 scale_alg must be 0 (OCP) or 1 (upward)")
    quantized = normalized.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return quantized, scale


def quantize_mxfp8_upward_reference(value):
    """Independent translation of official kernel.py act_quant_kernel, group size 32."""
    groups = value.float().unflatten(-1, (-1, MX_GROUP))
    maximum = groups.abs().amax(-1).clamp_min(1e-4)
    exponent = torch.ceil(torch.log2(maximum * (1.0 / 448.0)))
    scale = torch.pow(2.0, exponent)
    payload = (groups / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).flatten(-2)
    return payload, (exponent + 127).to(torch.uint8)


def quantize_grouped_mxfp8_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize grouped fixtures into NZ bytes with logical [..., G, K, N] shape."""
    payload, scale = _quantize_mxfp8_activation(weight)
    payload = payload.flatten(-2).transpose(-1, -2).contiguous()
    codes = encode_e8m0(scale).transpose(-1, -2).contiguous()
    return pack_fp8_nz(payload), pack_mx_b_scale(codes).view(getattr(torch, "float8_e8m0fnu", torch.uint8))


# E8M0 has no native dtype in some PyTorch versions, so it is always carried as uint8.
FP8_E4M3_MAX = 448.0

def _ocp_e8m0_codes_from_amax(amax: torch.Tensor) -> torch.Tensor:
    """Compute OCP shared-exponent codes for activations and random weight fixtures."""
    _, exponent = torch.frexp(amax.float())
    codes = exponent.to(torch.int32) - 1 - 8 + 127
    codes = codes.clamp(0, 255)
    return torch.where(amax == 0, torch.zeros_like(codes), codes).to(torch.uint8)


def pack_mx_a_scale(scale: torch.Tensor) -> torch.Tensor:
    """Return the A3 logical ND carrier layout."""
    return scale.contiguous()


def unpack_mx_a_scale(scale: torch.Tensor) -> torch.Tensor:
    """Return the A3 logical ND carrier layout."""
    return scale.contiguous()


def quantize_mxfp8_upward_e8m0(
    x: torch.Tensor
):
    """Match the released group-32 MXFP8 quantization and upward scale."""
    value = x.float()
    groups = value.reshape(*value.shape[:-1], -1, MX_GROUP)
    maximum = groups.abs().amax(dim=-1).clamp_min(1e-4)
    # Double precision keeps a one-ULP excess above a power of two from
    # rounding back onto the boundary before ceil.
    scale_exponent = torch.ceil(
        torch.log2((maximum * (1.0 / FP8_E4M3_MAX)).double())
    ).to(torch.int32)
    scale = torch.exp2(scale_exponent).float()
    payload = (
        (groups / scale.unsqueeze(-1))
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape_as(value)
    )
    codes = (scale_exponent + 127).to(torch.uint8)
    return payload, codes


def generate_mxfp8_weight_kn(out: int, inn: int, dequant_std: float, *, chan_cv: float = 0.5, seed: int = 0):
    """Generate MXFP8 weights in the device K-N layout with packed E8M0 scales."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(out, inn, generator=g) * torch.exp(chan_cv * torch.randn(out, 1, generator=g))
    groups = raw.reshape(out, inn // MX_GROUP, MX_GROUP)
    codes = _ocp_e8m0_codes_from_amax(groups.abs().amax(-1))
    scale = decode_e8m0(codes)
    quantized = (groups / scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    data_kn = quantized.reshape(out, inn).transpose(0, 1).contiguous()
    codes_kn = codes.transpose(0, 1).contiguous()
    decoded = data_kn.float() * decode_e8m0(codes_kn).repeat_interleave(MX_GROUP, dim=0)
    gain = dequant_std / decoded.float().std().clamp_min(1e-8)
    shift = int(torch.round(torch.log2(gain)).item())
    codes_kn = (codes_kn.to(torch.int32) + shift).clamp(0, 255).to(torch.uint8)
    scale_e8m0 = pack_mx_b_scale(codes_kn).contiguous()
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None:
        scale_e8m0 = scale_e8m0.view(e8m0)
    return data_kn, scale_e8m0


def unpack_mx_scale_codes(scale: torch.Tensor, *, side: str = "a") -> torch.Tensor:
    """Recover logical E8M0 codes from an A-ZZ/B-NN physical scale backing."""
    codes = scale.contiguous().view(torch.uint8)
    if side == "a":
        return unpack_mx_a_scale(codes)
    if side == "b":
        return unpack_mx_b_scale(codes)
    raise ValueError(f"side must be 'a' or 'b', got {side!r}")


@pl.jit
def validate_codecs(
    source: pl.Tensor[[16, 256], pl.FP32],
    fp4_source: pl.Tensor[[16, 256], pl.FP32],
    fp4_factors: pl.Tensor[[16, 1], pl.FP32],
    fp8: pl.Tensor[[16, 256], pl.UINT8],
    fp4: pl.Tensor[[16, 128], pl.UINT8],
    scales: pl.Tensor[[16, 256], pl.UINT8],
    encoded: pl.Out[pl.Tensor[[16, 256], pl.UINT8]],
    encoded_fp4: pl.Out[pl.Tensor[[16, 128], pl.UINT8]],
    decoded_fp8: pl.Out[pl.Tensor[[16, 256], pl.BF16]],
    decoded_fp4: pl.Out[pl.Tensor[[16, 256], pl.BF16]],
    decoded_scales: pl.Out[pl.Tensor[[16, 256], pl.FP32]],
):
    """Validate the finite cache code space and FP8 midpoint rounding."""
    with pl.spmd(1, name_hint="validate_cache_codecs"):
        _block = pl.tile.get_block_idx()
        value = pl.load(source, [0, 0], [16, 256])
        result = encode_fp8(value, 16, 256, integer_bits=False)
        encoded = pl.store(result, [0, 0], encoded)
        fp4_values = pl.load(fp4_source, [0, 0], [16, 256])
        fp4_scales = pl.load(fp4_factors, [0, 0], [16, 1])
        fp4_result = pl.reshape(encode_fp4(fp4_values, fp4_scales, 16, 256), [16, 128])
        encoded_fp4 = pl.store(fp4_result, [0, 0], encoded_fp4)
        raw_fp8 = pl.load(fp8, [0, 0], [16, 256])
        value_fp8 = decode_fp8(raw_fp8, 16, 256)
        decoded_fp8 = pl.store(value_fp8, [0, 0], decoded_fp8)
        raw_fp4 = pl.load(fp4, [0, 0], [16, 128])
        value_fp4 = decode_fp4(raw_fp4, 16, 256)
        decoded_fp4 = pl.store(value_fp4, [0, 0], decoded_fp4)
        raw_scales = pl.load(scales, [0, 0], [16, 256])
        value_scales = decode_scale(raw_scales, 16, 256)
        decoded_scales = pl.store(value_scales, [0, 0], decoded_scales)
    return encoded, encoded_fp4, decoded_fp8, decoded_fp4, decoded_scales


if __name__ == "__main__":
    import argparse

    from golden import TensorSpec, ratio_allclose, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    codes = torch.arange(256, dtype=torch.uint8)
    finite_codes = codes[(codes & 127) != 127]
    positive = codes[:127].view(torch.float8_e4m3fn).float()
    midpoints = (positive[1:] + positive[:-1]) * 0.5
    lower = torch.nextafter(midpoints, torch.full_like(midpoints, -float("inf")))
    upper = torch.nextafter(midpoints, torch.full_like(midpoints, float("inf")))
    boundaries = torch.cat((midpoints, lower, upper))
    values = torch.cat((finite_codes.view(torch.float8_e4m3fn).float(), boundaries, -boundaries))
    values = torch.cat((values, torch.tensor([-1000.0, 1000.0, -0.0, 0.0])))
    source = values.repeat((4096 + values.numel() - 1) // values.numel())[:4096].reshape(16, 256)
    fp8 = finite_codes.repeat((4096 + finite_codes.numel() - 1) // finite_codes.numel())[:4096].reshape(16, 256)
    fp4 = codes.repeat(8).reshape(16, 128)
    scales = codes[:255].repeat(17)[:4096].reshape(16, 256)
    fp4_factors = torch.tensor([0.001953125, 0.11328125, 0.12109375, 1.5]).repeat(4).reshape(16, 1)
    fp4_midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    fp4_midpoints = fp4_midpoints.repeat(37)[:256].unsqueeze(0) * fp4_factors
    fp4_below = torch.nextafter(fp4_midpoints, torch.full_like(fp4_midpoints, -float("inf")))
    fp4_above = torch.nextafter(fp4_midpoints, torch.full_like(fp4_midpoints, float("inf")))
    fp4_source = torch.stack((fp4_midpoints, fp4_below, fp4_above, -fp4_midpoints), dim=-1)
    fp4_source = fp4_source.flatten(1)[:, :256].contiguous()
    fp4_source[:, :2] = torch.tensor([0.0, -0.0])

    def golden(tensors):
        tensors["encoded"].copy_(tensors["source"].clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8))
        normalized = tensors["fp4_source"].double() / tensors["fp4_factors"].double()
        tensors["encoded_fp4"].copy_(_pack_fp4(_nearest_fp4_indices(normalized, round_to_even=True)))
        tensors["decoded_fp8"].copy_(tensors["fp8"].view(torch.float8_e4m3fn).bfloat16())
        tensors["decoded_fp4"].copy_(_unpack_fp4(tensors["fp4"]).bfloat16())
        tensors["decoded_scales"].copy_(torch.exp2(tensors["scales"].float() - 127.0))

    inputs = [("source", source), ("fp4_source", fp4_source), ("fp4_factors", fp4_factors),
              ("fp8", fp8), ("fp4", fp4), ("scales", scales)]
    specs = [TensorSpec(name, list(value.shape), value.dtype, init_value=value) for name, value in inputs]
    output_types = {"encoded": torch.uint8, "encoded_fp4": torch.uint8, "decoded_fp8": torch.bfloat16,
                    "decoded_fp4": torch.bfloat16, "decoded_scales": torch.float32}
    specs.extend(TensorSpec(name, [16, 128 if name == "encoded_fp4" else 256], dtype)
                 for name, dtype in output_types.items())
    result = run(
        fn=validate_codecs,
        specs=specs,
        golden_fn=golden,
        compare_fn={name: ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0) for name in output_types},
        config={"backend_type": args.platform, "execution_mode": args.sim, "device_id": args.device},
        compile_only=args.compile_only,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)


def mapped_fp4_cache_compare(
    mapping_name: str,
    *,
    mapping_shape: tuple[int, ...],
    block_size: int,
    pool_name: str,
    leading_rank_axis: bool = False,
    max_error_ratio: float = 0.005,
):
    """Bound sparse E2M1 changes after floating-point model computation.

    The existing mapped comparator keeps every unwritten byte exact and bounds
    differing written bytes by the declared ratio. A second, unconditional gate
    rejects sign changes (including signed zero) or a jump over more than one
    magnitude level in either nibble. This is an end-to-end numerical policy,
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
        sign_changed = torch.bitwise_and(torch.bitwise_xor(a, e), 0x88) != 0
        if bool(sign_changed.any()):
            return False, f"{pool_name}: E2M1 sign changed in {int(sign_changed.sum())} byte(s)"
        low_distance = ((a & 7) - (e & 7)).abs()
        high_distance = (((a >> 4) & 7) - ((e >> 4) & 7)).abs()
        invalid = (low_distance > 1) | (high_distance > 1)
        if bool(invalid.any()):
            return False, f"{pool_name}: E2M1 magnitude skips a level in {int(invalid.sum())} byte(s)"
        return True, ""

    return compare
