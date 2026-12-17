# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compression projections, rotary embedding, cache publication, and ratio-2 ring state."""

import pypto.language as pl

from ..compressor import C1A_PROJ_M_TILE, HEAD_DIM, STATE_WIDTH, _c1a_publish_quantize, _c1a_publish_rotate
from ..config import (
    B_DYN,
    C2A_STORAGE_ROWS,
    CMP_BLOCKS_DYN,
    COMPRESSED_CACHE_BYTES,
    Q_START_DYN,
    STATE_BLOCKS_DYN,
    STATE_CAPACITY,
    T_DYN,
)
from .spark_ops import pool_eight


@pl.jit.inline(auto_scope=False)
def _c1a_publish_normalize(
    source: pl.Tile[[4096], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[512], pl.BF16, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
):
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(rows):
            summed = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            # Sum squared values by segment.
            for segment in pl.hardware_loop(8):
                value = pl.reg.convert(pl.reg.load(source, row * 512 + segment * 64, lanes=64), dtype=pl.FP32)
                summed = pl.reg.add(summed, pl.reg.mul(value, value, full), full)
            sum_one = pl.reg.reduce_sum(summed, full, reassoc=True)
            scalar_mask = pl.reg.full_mask(lanes=1)
            mean = pl.reg.muls(sum_one, 1.0 / 512.0, scalar_mask)
            rms = pl.reg.sqrt(pl.reg.adds(mean, 1e-20, scalar_mask), scalar_mask)
            inverse_one = pl.reg.div(pl.reg.broadcast(1.0, lanes=1, dtype=pl.FP32), rms, scalar_mask)
            inverse = pl.reg.broadcast(inverse_one, lanes=64, dtype=pl.FP32)
            for segment in pl.hardware_loop(8):
                value = pl.reg.convert(pl.reg.load(source, row * 512 + segment * 64, lanes=64), dtype=pl.FP32)
                gain = pl.reg.convert(pl.reg.load(weight, segment * 64, lanes=64), dtype=pl.FP32)
                value = pl.reg.mul(pl.reg.mul(value, inverse, full), gain, full)
                bf = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                _source_write = pl.reg.store(source, row * 512 + segment * 64, bf)
    return source


@pl.jit.inline(auto_scope=False)
def _c1a_publish_flush(
    inputs: pl.Tile[[8, HEAD_DIM], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[HEAD_DIM], pl.BF16, pl.Mem.Vec],
    cosv: pl.Tile[[8, 64], pl.FP32, pl.Mem.Vec],
    sinv: pl.Tile[[8, 64], pl.FP32, pl.Mem.Vec],
    targets: pl.Tile[[8], pl.INT64, pl.Mem.Vec],
    tokens: pl.Tile[[8], pl.INT32, pl.Mem.Vec],
    latent: pl.Tensor,
    cache: pl.Tensor,
    cache_scales: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
    source: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
):
    # Explicit pipe events give this kernel ownership of Tile-level synchronization.
    pl.system.set_flag(pl.PipeType.S, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.S, pl.PipeType.MTE2, 0)
    for row in pl.range(rows):
        load_token = pl.cast(pl.tile.read(tokens, [row]), pl.INDEX)
        inputs = pl.tile.gather_row(inputs, source, [row, 0], [load_token, 0], [1, HEAD_DIM])
        cosv = pl.tile.gather_row(cosv, cosine, [row, 0], [load_token, 0], [1, 32])
        sinv = pl.tile.gather_row(sinv, sine, [row, 0], [load_token, 0], [1, 32])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    flat_inputs = pl.reshape(inputs, [4096])
    norm = _c1a_publish_normalize(flat_inputs, weight, rows)
    # Each token is visited once, so latent rows can be written as a batch.
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    norm_rows = pl.reshape(norm, [8, HEAD_DIM])
    for row in pl.range(rows):
        token = pl.tile.read(tokens, [row])
        value = pl.tile.slice(norm_rows, [1, HEAD_DIM], [row, 0])
        pl.store(value, [token, 0], latent)
    # RoPE overwrites norm in place. Wait until MTE3 has read the whole batch.
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    rotated = _c1a_publish_rotate(norm, pl.reshape(cosv, [512]), pl.reshape(sinv, [512]), rows)
    payload, bf_factors = _c1a_publish_quantize(rotated, rows)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    payload_rows = pl.reshape(payload, [8, HEAD_DIM])
    bf_factor_rows = pl.reshape(bf_factors, [8, 64])
    for row in pl.range(rows):
        target = pl.tile.read(targets, [row])
        if target >= 0:
            value_fp4 = pl.tile.slice(payload_rows, [1, HEAD_DIM // 2], [row, 0])
            pl.store(value_fp4, [target, 0], cache)
            factors_cmp = pl.tile.slice(bf_factor_rows, [1, 32], [row, 0])
            scale_bytes = pl.reinterpret_view(factors_cmp, pl.UINT8)
            pl.store(scale_bytes, [target, 256], cache_scales)
            # Cache slots may repeat. Finish both writes before publishing another slot.
            pl.system.barrier(pipe=pl.PipeType.MTE3)
    # A subsequent batch reuses UB for its gathers and VF outputs.
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return cache


@pl.jit.inline(auto_scope=False)
def _c1a_publish_body(
    source: pl.Tensor,
    weight: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    cache_scales: pl.Tensor,
    latent: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    gamma = pl.reshape(pl.load(weight, [0], [HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
    inputs = pl.tile.create([8, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    cosv = pl.tile.create([8, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    sinv = pl.tile.create([8, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    targets = pl.tile.create([8], dtype=pl.INT64, target_memory=pl.Mem.Vec)
    tokens = pl.tile.create([8], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    pending = 0
    for base in pl.range(0, num_tokens, 32):
        count = pl.min(32, num_tokens - base)
        slot_tile = pl.load(slots, [base], [32], valid_shape=[count], target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.S, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.S, 0)
        for lane in pl.range(count):
            token = base + lane
            slot = pl.tile.read(slot_tile, [lane])
            owner = pl.cast(slot // 128, pl.INDEX) % workers
            if slot < 0:
                owner = token // 8 % workers
            if owner == worker:
                _target = pl.tile.write(targets, [pending], slot)
                _token = pl.tile.write(tokens, [pending], pl.cast(token, pl.INT32))
                pending = pending + 1
                if pending == 8:
                    cache = _c1a_publish_flush(
                        inputs,
                        gamma,
                        cosv,
                        sinv,
                        targets,
                        tokens,
                        latent,
                        cache,
                        cache_scales,
                        pending,
                        source,
                        cosine,
                        sine,
                    )
                    pending = 0
        pl.system.set_flag(pl.PipeType.S, pl.PipeType.MTE2, 0)
        pl.system.wait_flag(pl.PipeType.S, pl.PipeType.MTE2, 0)
    if pending > 0:
        cache = _c1a_publish_flush(
            inputs,
            gamma,
            cosv,
            sinv,
            targets,
            tokens,
            latent,
            cache,
            cache_scales,
            pending,
            source,
            cosine,
            sine,
        )
    return cache


@pl.jit.incore
def _c1a_compress_python(
    source: pl.Tensor,
    slots: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    norm_weight: pl.Tensor,
    cache: pl.InOut[pl.Tensor],
    cache_scales: pl.InOut[pl.Tensor],
    latent: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Normalize, retain unrotated latent, and publish nearest-even E2M1 rows."""
    _c1a_publish_body(source, norm_weight, cosine, sine, slots, cache, cache_scales, latent, num_tokens)


@pl.jit.inline(auto_scope=False)
def c1a_compressor_publish(
    source: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Normalize and publish MXFP4 rows while retaining the unrotated latent."""
    active_tokens = pl.cast(num_tokens, pl.INT32)
    row_groups = (active_tokens + 2 * C1A_PROJ_M_TILE - 1) // (2 * C1A_PROJ_M_TILE)
    workers = pl.max(pl.min(pl.min(active_tokens, row_groups * 8), pl.system.available_cluster_count()), 1)
    flat_cache = pl.reshape(cache, [pl.tensor.dim(cache, 0) * 128, COMPRESSED_CACHE_BYTES])
    # Both aliases use the physical 320-byte row pitch.
    # Payload writes [0, 256), scales write [256, 320).
    scale_cache = flat_cache
    with pl.spmd(workers, name_hint="c1a_compress_python"):
        _c1a_compress_python(
            source,
            slots,
            cosine,
            sine,
            norm_weight,
            flat_cache,
            scale_cache,
            latent,
            active_tokens,
        )
    return cache


@pl.jit.inline(auto_scope=False)
def c2a_compressor_publish(
    kv_proj: pl.Tensor[[T_DYN, HEAD_DIM], pl.FP32],
    score_proj: pl.Tensor[[T_DYN, HEAD_DIM], pl.FP32],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32],
    norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.Tensor[[CMP_BLOCKS_DYN, C2A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    partition: pl.constexpr,
):
    with pl.spmd(8, name_hint="pool_eight", allow_early_resolve=True) as completed:
        pool_eight(
            kv_proj,
            score_proj,
            position_ids,
            norm_weight,
            state_block_table,
            slots,
            cosine,
            sine,
            state_cache,
            latent,
            cache,
        )
    return completed
