# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared V4.1 Q/KV projection, normalization, RoPE, and window cache publication."""

from __future__ import annotations

import pypto.language as pl

from ..config import T_PAD
from ..gemm import mx_projection_tile
from ..hc import hc_head_norm, hc_rms
from ..qkv_proj_rope import (
    HEAD_DIM,
    KV_PROJ_K_TILE,
    KV_PROJ_N_TILE,
    WINDOW_HEAD_DIM,
    WINDOW_PAGE_SIZE,
    WINDOW_PUBLISH_WORKER_TILE,
    WINDOW_ROW_TILE,
    WINDOW_SLOT_TILE,
    D,
    _window_slot_owner,
)
from . import INCLUDES, KERNELS
from .comm_mesh import hc_norm_quant_from_collapsed


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "index_seed.cpp",
    aiv_source=KERNELS / "index_seed.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def index_seed(
    projected: pl.Tensor,
    total: pl.Tensor,
    gamma: pl.Tensor,
    w: pl.Tensor,
    sw: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    latent: pl.Out[pl.Tensor],
    q: pl.Out[pl.Tensor],
    sq: pl.Out[pl.Tensor],
    idx: pl.Out[pl.Tensor],
    sidx: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "stream_query_a.cpp",
    aiv_source=KERNELS / "stream_query_a.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def latent_kv(
    x: pl.Tensor,
    s: pl.Tensor,
    w: pl.Tensor,
    sw: pl.Tensor,
    v: pl.Tensor,
    sv: pl.Tensor,
    latent: pl.Out[pl.Tensor],
    sums: pl.Out[pl.Tensor],
    key: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "stream_query_b.cpp",
    aiv_source=KERNELS / "stream_query_b.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def query_rotate(
    q: pl.Tensor,
    sq: pl.Tensor,
    w: pl.Tensor,
    sw: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    y: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "mx_query.hpp", include_dirs=INCLUDES)
def up_query(
    x: pl.Tensor,
    sums: pl.Tensor,
    gamma: pl.Tensor,
    bf: pl.Out[pl.Tensor],
    y: pl.Out[pl.Tensor],
    sy: pl.Out[pl.Tensor],
    count: pl.Scalar[pl.INT32],
): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "mx_rows.hpp", include_dirs=INCLUDES)
def up_input(
    x: pl.Tensor,
    y: pl.Out[pl.Tensor],
    sy: pl.Out[pl.Tensor],
    width: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def q_norm_quant_from_partials(
    projected: pl.Tensor,
    q_sq_partials: pl.Tensor,
    weight: pl.Tensor,
    latent: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
):
    """Normalize and quantize one query strip per worker using row sum-of-squares partials."""
    with pl.spmd(20, name_hint="up_latent_quant", allow_early_resolve=True):
        up_query(projected, q_sq_partials, weight, latent, payload, scales, pl.cast(active, pl.INT32))


@pl.jit.inline(auto_scope=False)
def qkv_quant(
    x: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """Quantize shared Q/KV inputs with padded rows and M16-packed scales."""
    payload = pl.create_tensor([T_PAD, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, T_PAD * (D // 32)], dtype=pl.FP8E8M0)
    return qkv_quant_into(x, num_tokens, payload, scales)


@pl.jit.inline(auto_scope=False)
def qkv_quant_into(x: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], payload: pl.Tensor, scales: pl.Tensor):
    with pl.spmd(64, name_hint="input_quant", allow_early_resolve=True):
        up_input(x, payload, scales, pl.cast(D, pl.INT32), num_tokens)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def attention_norm_quant(
    residual: pl.Tensor,
    pre: pl.Tensor,
    weight: pl.Tensor,
    normalized: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    collapsed: pl.Tensor,
    sq_partials: pl.Tensor,
    use_collapsed: pl.Scalar[pl.BOOL],
    write_bf16: pl.constexpr,
):
    payload = pl.create_tensor([T_PAD, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, T_PAD * (D // 32)], dtype=pl.FP8E8M0)
    inv_rms = pl.create_tensor([T_PAD, 1], dtype=pl.FP32)
    if use_collapsed:
        hc_norm_quant_from_collapsed(
            collapsed,
            sq_partials,
            weight,
            num_tokens,
            normalized,
            payload,
            scales,
            inv_rms,
            write_bf16,
            emit_hc_inv_rms=True,
        )
    else:
        hc_head_norm(residual, pre, weight, normalized, num_tokens, worker_limit=64)
        qkv_quant_into(normalized, num_tokens, payload, scales)
        hc_rms(residual, inv_rms, rms_worker_limit=64)
    return payload, scales, inv_rms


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
    rounded_rows = pl.tile.create(
        [WINDOW_ROW_TILE * WINDOW_HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec
    )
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
            variance = pl.reg.adds(pl.reg.muls(total, 1.0 / WINDOW_HEAD_DIM, full), 1.0e-20, full)
            _variance_written = pl.reg.store(inverse_tiles, row * 64, variance, full)

    with pl.reg_scope():
        correction_full = pl.reg.full_mask(lanes=64)
        correction_one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for correction_row in pl.hardware_loop(rows):
            correction_variance = pl.reg.load(inverse_tiles, correction_row * 64, lanes=64)
            reciprocal = pl.reg.div(correction_one, correction_variance, correction_full)
            root = pl.reg.sqrt(reciprocal, correction_full)
            product = pl.reg.mul(
                pl.reg.muls(correction_variance, -0.5, correction_full), root, correction_full
            )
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
            gain = pl.reg.convert(
                pl.reg.load(weight, (WINDOW_HEAD_DIM // 64 - 1) * 64, lanes=64), dtype=pl.FP32
            )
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
                group_scale = pl.reg.muls(
                    pl.reg.maximums(group_max, 1.0e-4, group_mask), 1.0 / 448.0, group_mask
                )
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
def _flush_window(
    inputs: pl.Tile[[WINDOW_ROW_TILE, WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[WINDOW_ROW_TILE, 32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[WINDOW_ROW_TILE, 32], pl.FP32, pl.Mem.Vec],
    targets: pl.Tile[[WINDOW_ROW_TILE], pl.INT64, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
    cache: pl.Tensor,
):
    raw = pl.reshape(inputs, [WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    cos = pl.reshape(cosine, [WINDOW_ROW_TILE * 32])
    sin = pl.reshape(sine, [WINDOW_ROW_TILE * 32])
    # Expose the populated prefix as valid columns for the specialized VF calls.
    raw = pl.reshape(raw, [1, WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    raw = pl.tile.slice(
        raw, [1, WINDOW_ROW_TILE * WINDOW_HEAD_DIM], [0, 0], valid_shape=[1, rows * WINDOW_HEAD_DIM]
    )
    raw = pl.reshape(raw, [WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    cos = pl.reshape(cos, [1, WINDOW_ROW_TILE * 32])
    cos = pl.tile.slice(cos, [1, WINDOW_ROW_TILE * 32], [0, 0], valid_shape=[1, rows * 32])
    cos = pl.reshape(cos, [WINDOW_ROW_TILE * 32])
    sin = pl.reshape(sin, [1, WINDOW_ROW_TILE * 32])
    sin = pl.tile.slice(sin, [1, WINDOW_ROW_TILE * 32], [0, 0], valid_shape=[1, rows * 32])
    sin = pl.reshape(sin, [WINDOW_ROW_TILE * 32])
    # A constant row count lets PTOAS prove the VF buffers do not overlap.
    if rows == 2:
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
    factor_bytes = pl.reinterpret_view(factors, pl.UINT8)
    factor_rows = pl.reshape(factor_bytes, [WINDOW_ROW_TILE, WINDOW_HEAD_DIM // 16])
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
        value = pl.tile.slice(
            payload_rows, [WINDOW_ROW_TILE, WINDOW_HEAD_DIM], [row, 0], valid_shape=[count, WINDOW_HEAD_DIM]
        )
        factor = pl.tile.slice(
            factor_rows,
            [WINDOW_ROW_TILE, WINDOW_HEAD_DIM // 16],
            [row, 0],
            valid_shape=[count, WINDOW_HEAD_DIM // 16],
        )
        _payload = pl.store(value, [slot, 0], cache)
        _scales = pl.store(factor, [slot, WINDOW_HEAD_DIM], cache)
        next_row = row + count
        final_row = pl.yield_(next_row)
    return cache


@pl.jit.incore
def norm_rope_publish(
    source: pl.Tensor,
    weight: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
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
                inputs = pl.tile.gather_row(
                    inputs,
                    source,
                    [pending, 0],
                    [token, 0],
                    [WINDOW_ROW_TILE, WINDOW_HEAD_DIM],
                    valid_shape=[run, WINDOW_HEAD_DIM],
                )
                cosv = pl.tile.gather_row(
                    cosv, cosine, [pending, 0], [token, 0], [WINDOW_ROW_TILE, 32], valid_shape=[run, 32]
                )
                sinv = pl.tile.gather_row(
                    sinv, sine, [pending, 0], [token, 0], [WINDOW_ROW_TILE, 32], valid_shape=[run, 32]
                )
                lane = lane + run
                pending = pending + run
                if pending == WINDOW_ROW_TILE:
                    cache = _flush_window(inputs, gamma, cosv, sinv, targets, WINDOW_ROW_TILE, cache)
                    pending = 0
            else:
                lane = lane + 1
    if pending > 0:
        cache = _flush_window(inputs, gamma, cosv, sinv, targets, pending, cache)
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
    flat_cache = pl.reshape(cache, [cache_rows, 544])
    with pl.spmd(workers, name_hint="norm_rope_pub_win", allow_early_resolve=True):
        _published = norm_rope_publish(
            kv_projection, kv_norm_weight, rope_cos, rope_sin, slots, flat_cache, num_tokens
        )
    return cache


@pl.jit.inline(auto_scope=False)
def kv_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    weight_nz: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN, pl.NZ] = weight[:, :]
    for block in pl.spmd(HEAD_DIM // KV_PROJ_N_TILE, name_hint="proj_kv", allow_early_resolve=True):
        col = block * KV_PROJ_N_TILE
        acc = mx_projection_tile(
            payload,
            scales,
            weight_nz,
            weight_scale,
            0,
            0,
            col,
            D,
            KV_PROJ_K_TILE,
            KV_PROJ_N_TILE,
            banks=1,
            batched_nz=False,
            scale_slot=0,
        )
        rounded = pl.cast(acc, pl.BF16, mode="rint")
        value = pl.set_validshape(rounded, pl.cast(num_tokens, pl.INDEX), KV_PROJ_N_TILE)
        pl.store(value, [0, col], output)
    return output


@pl.jit.inline(auto_scope=False)
def project_combined(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    query_latent: pl.Tensor,
    query: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    key: pl.Tensor,
    defer_query: pl.constexpr,
):
    projected = pl.create_tensor([16, 1280], dtype=pl.BF16)
    total = pl.create_tensor([20, 16], dtype=pl.FP32)
    with pl.spmd(28, name_hint="project_qkv", allow_early_resolve=True):
        latent_kv(payload, scales, wq_a, wq_a_scale, wkv, wkv_scale, projected, total, key)
    x = pl.create_tensor([16, 1280], dtype=pl.FP8E4M3FN)
    sx = pl.create_tensor([1, 640], dtype=pl.FP8E8M0)
    q_norm_quant_from_partials(
        projected, total, q_norm_weight, query_latent, x, sx, pl.cast(num_tokens, pl.INDEX)
    )
    if not defer_query:
        with pl.spmd(32, name_hint="project_q_tail", allow_early_resolve=True):
            query_rotate(x, sx, wq_b, wq_b_scale, rope_cos, rope_sin, query)
    return x, sx


@pl.jit.inline(auto_scope=False)
def seed_project(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    gamma: pl.Tensor,
    wi: pl.Tensor,
    si: pl.Tensor,
    co: pl.Tensor,
    sn: pl.Tensor,
    latent: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    key: pl.Tensor,
    idx: pl.Tensor,
    sidx: pl.Tensor,
):
    projected = pl.create_tensor([16, 1280], dtype=pl.BF16)
    total = pl.create_tensor([20, 16], dtype=pl.FP32)
    with pl.spmd(28, name_hint="project_qkv", allow_early_resolve=True):
        latent_kv(payload, scales, wq_a, wq_a_scale, wkv, wkv_scale, projected, total, key)
    q = pl.create_tensor([16, 1280], dtype=pl.FP8E4M3FN)
    sq = pl.create_tensor([1, 640], dtype=pl.FP8E8M0)
    with pl.spmd(32, name_hint="normalize_and_seed", sync_start=True, allow_early_resolve=True):
        index_seed(projected, total, gamma, wi, si, co, sn, latent, q, sq, idx, sidx)
    return q, sq
