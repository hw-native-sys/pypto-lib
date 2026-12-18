# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Compression projections, rotary embedding, cache publication, and ratio-2 ring state."""

import pypto.language as pl
import pypto.language.distributed as pld

import torch

from config import (
    FLASH as M, STATE_CAPACITY, B_DYN, Q_START_DYN, STATE_BLOCKS_DYN, T_DYN, CMP_BLOCKS_DYN,
    COMPRESSED_CACHE_BYTES, C2A_STORAGE_ROWS, CP_SIZE, LOCAL_T_DYN,
)
from prefill_cp_allgather import prefill_cp_gather_rows
from quant import unpack_bf16_nz
from rmsnorm import golden_rms_norm


# model config
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
EPS = M.rms_norm_eps
STATE_WIDTH = 2 * M.head_dim

# tiling
C1A_PROJ_M_TILE = 48
C1A_PROJ_N_TILE = 64
C1A_PROJ_K_TILE = 512
C2A_PROJ_M_TILE = 80
C2A_PROJ_K_TILE = 256
# Both large prefill tiles produce 32 output blocks per 2048 active rows.
PREFILL_PROJ_WAVE_ROWS = 2048


@pl.jit.inline(auto_scope=False)
def c1a_compressor_project(
    source: pl.Tensor,
    weight: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    row_tiles_per_group: pl.constexpr,
    weight_cache: pl.constexpr,
):
    """Project NZ weights with full-height Cube tiles and store active rows."""
    group_rows = row_tiles_per_group * m_tile
    row_groups = (num_tokens + group_rows - 1) // group_rows
    workers = pl.max(pl.min(row_groups * (HEAD_DIM // n_tile), pl.system.available_cluster_count()), 1)
    with pl.spmd(workers, name_hint="proj_cmp") as projected:
        with pl.at(level=pl.Level.CORE_GROUP):
            worker = pl.tile.get_block_idx()
            task_stride = pl.max(workers, 1)
            row_blocks = (num_tokens + m_tile - 1) // m_tile
            for task in pl.range(worker, row_blocks * (HEAD_DIM // n_tile), task_stride):
                row_block = task // (HEAD_DIM // n_tile)
                col = task % (HEAD_DIM // n_tile) * n_tile
                row = row_block * m_tile
                rows = pl.max(pl.min(m_tile, num_tokens - row), 0)
                a = pl.load(
                    source, [row, 0], [m_tile, k_tile],
                    valid_shape=[rows, k_tile], target_memory=pl.Mem.Mat,
                )
                b = pl.load(weight, [0, col], [k_tile, n_tile], target_memory=pl.Mem.Mat, cache=weight_cache)
                full_a = pl.set_validshape(a, m_tile, k_tile)
                acc = pl.matmul(full_a, b)
                for k in pl.pipeline(k_tile, D, k_tile, stage=2):
                    a = pl.load(
                        source, [row, k], [m_tile, k_tile],
                        valid_shape=[rows, k_tile], target_memory=pl.Mem.Mat,
                    )
                    b = pl.load(weight, [k, col], [k_tile, n_tile], target_memory=pl.Mem.Mat, cache=weight_cache)
                    full_a = pl.set_validshape(a, m_tile, k_tile)
                    acc = pl.matmul_acc(acc, full_a, b)
                value = pl.set_validshape(acc, rows, n_tile)
                output = pl.store(value, [row, col], output)
    return output, projected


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
            rms = pl.reg.sqrt(pl.reg.adds(mean, 1e-6, scalar_mask), scalar_mask)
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
def _c1a_publish_rotate(
    source: pl.Tile[[4096], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[512], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[512], pl.FP32, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
):
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        lower = pl.reg.active_mask(32, lanes=64)
        for row in pl.hardware_loop(rows):
            value = pl.reg.convert(pl.reg.load(source, row * 512 + 448, lanes=64), dtype=pl.FP32)
            cosv = pl.reg.load(cosine, row * 64, lanes=64)
            sinv = pl.reg.load(sine, row * 64, lanes=64)
            even, odd = pl.reg.dintlv(value, value, full)
            real = pl.reg.sub(pl.reg.mul(even, cosv, lower), pl.reg.mul(odd, sinv, lower), lower)
            imag = pl.reg.add(pl.reg.mul(even, sinv, lower), pl.reg.mul(odd, cosv, lower), lower)
            interleaved, unused = pl.reg.intlv(real, imag, full)
            bf = pl.reg.convert(interleaved, dtype=pl.BF16, rounding="R", saturate=False)
            _source_write = pl.reg.store(source, row * 512 + 448, bf)
        pl.reg.mem_bar("VST_VLD")
    return source


@pl.jit.inline(auto_scope=False)
def _c1a_publish_quantize(
    source: pl.Tile[[4096], pl.BF16, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
):
    packed = pl.tile.create([4096], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    maxima = pl.tile.create([256], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    rounded = pl.tile.create([512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    factors = pl.tile.create([512], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        lower = pl.reg.active_mask(32, lanes=64)
        scale_mask = pl.reg.active_mask(32, lanes=64)
        scale_indices = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT16)
        full16 = pl.reg.full_mask(lanes=128)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        group_indices = pl.reg.shift_rights(lane, 4, full)
        for row in pl.hardware_loop(rows):
            for chunk in pl.hardware_loop(4):
                bf = pl.reg.load(source, row * 512 + chunk * 128, lanes=128)
                bits = pl.reg.interpret_cast(bf, dtype=pl.UINT16)
                abs_bits = pl.reg.bitwise_and(bits, pl.reg.broadcast(32767, lanes=128, dtype=pl.UINT16), full16)
                group_max_bits = pl.reg.reduce_max(abs_bits, full16, group_size=16)
                bf_max = pl.reg.interpret_cast(group_max_bits, dtype=pl.BF16)
                _maxima_write = pl.reg.store(maxima, row * 32 + chunk * 8, bf_max)
            pl.reg.mem_bar("VST_VLD")
            # Mask the gather so each row reads only its 32 initialized maxima.
            row_maxima = pl.reg.gather(maxima, scale_indices, scale_mask, base_offset=row * 32)
            maximum = pl.reg.convert(row_maxima, dtype=pl.FP32)
            scale32 = pl.reg.maximums(pl.reg.muls(maximum, 1.0 / 6.0, scale_mask), 0.001953125, scale_mask)
            scale32 = pl.reg.minimums(scale32, 448.0, scale_mask)
            stored_scale = pl.reg.convert(scale32, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
            scale_bytes = pl.reg.interpret_cast(stored_scale, dtype=pl.UINT8)
            _factors_write = pl.reg.store(factors, row * 64, scale_bytes, scale_mask)
            rounded_scale = pl.reg.convert(stored_scale, dtype=pl.FP32)
            _rounded_write = pl.reg.store(rounded, row * 64, rounded_scale, scale_mask)
            pl.reg.mem_bar("VST_VLD")
            for segment in pl.hardware_loop(8):
                value = pl.reg.convert(pl.reg.load(source, row * 512 + segment * 64, lanes=64), dtype=pl.FP32)
                offsets = pl.reg.adds(group_indices, pl.cast(row * 64 + segment * 4, pl.UINT32), full)
                scale = pl.reg.gather(rounded, offsets, full)
                normalized = pl.reg.div(value, scale, full)
                magnitude = pl.reg.abs(normalized, full)
                codes = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                selected = pl.reg.compares(magnitude, 0.25, full, predicate="gt")
                codes = pl.reg.select(selected, pl.reg.broadcast(1, lanes=64, dtype=pl.INT32), codes)
                selected = pl.reg.compares(magnitude, 0.75, full, predicate="ge")
                codes = pl.reg.select(selected, pl.reg.broadcast(2, lanes=64, dtype=pl.INT32), codes)
                selected = pl.reg.compares(magnitude, 1.25, full, predicate="gt")
                codes = pl.reg.select(selected, pl.reg.broadcast(3, lanes=64, dtype=pl.INT32), codes)
                selected = pl.reg.compares(magnitude, 1.75, full, predicate="ge")
                codes = pl.reg.select(selected, pl.reg.broadcast(4, lanes=64, dtype=pl.INT32), codes)
                selected = pl.reg.compares(magnitude, 2.5, full, predicate="gt")
                codes = pl.reg.select(selected, pl.reg.broadcast(5, lanes=64, dtype=pl.INT32), codes)
                selected = pl.reg.compares(magnitude, 3.5, full, predicate="ge")
                codes = pl.reg.select(selected, pl.reg.broadcast(6, lanes=64, dtype=pl.INT32), codes)
                selected = pl.reg.compares(magnitude, 5.0, full, predicate="gt")
                codes = pl.reg.select(selected, pl.reg.broadcast(7, lanes=64, dtype=pl.INT32), codes)
                sign = pl.reg.interpret_cast(normalized, dtype=pl.INT32)
                sign = pl.reg.shift_rights(sign, 28, full)
                sign = pl.reg.bitwise_and(sign, pl.reg.broadcast(8, lanes=64, dtype=pl.INT32), full)
                codes = pl.reg.bitwise_or(codes, sign, full)
                even_code, odd_code = pl.reg.dintlv(codes, codes, full)
                odd_code = pl.reg.shift_lefts(odd_code, 4, lower)
                byte_code = pl.reg.bitwise_or(even_code, odd_code, lower)
                signed_bytes = pl.reg.convert(byte_code, dtype=pl.INT8, saturate=False)
                bytes8 = pl.reg.interpret_cast(signed_bytes, dtype=pl.UINT8)
                _payload = pl.reg.store(packed, row * HEAD_DIM + segment * 32, bytes8, lower)
    return (packed, factors)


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
    payload, factors = _c1a_publish_quantize(rotated, rows)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    payload_rows = pl.reshape(payload, [8, HEAD_DIM])
    factor_rows = pl.reshape(factors, [8, 64])
    for row in pl.range(rows):
        target = pl.tile.read(targets, [row])
        if target >= 0:
            value_fp4 = pl.tile.slice(payload_rows, [1, HEAD_DIM // 2], [row, 0])
            pl.store(value_fp4, [target, 0], cache)
            factors_cmp = pl.tile.slice(factor_rows, [1, 32], [row, 0])
            pl.store(factors_cmp, [target, 256], cache_scales)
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
            # Two cache rows occupy nine 64-byte lines, so keep each pair on one worker.
            owner = pl.cast(slot // 2, pl.INDEX) % workers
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
            inputs, gamma, cosv, sinv, targets, tokens, latent, cache, cache_scales, pending, source, cosine, sine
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
    _published = _c1a_publish_body(source, norm_weight, cosine, sine, slots, cache, cache_scales, latent, num_tokens)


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
    workers = pl.max(pl.min(pl.min(active_tokens, row_groups * 8), pl.system.available_aiv_count()), 1)
    flat_cache = pl.reshape(cache, [pl.tensor.dim(cache, 0) * 128, COMPRESSED_CACHE_BYTES])
    # Both fields share the physical cache row pitch.
    scale_cache = flat_cache
    with pl.spmd(workers, name_hint="c1a_compress_python"):
        _c1a_compress_python(
            source, slots,
            cosine, sine, norm_weight,
            flat_cache, scale_cache,
            latent, active_tokens,
        )
    return cache


@pl.jit.inline
def _c2a_compressor_project_tile(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    weight: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    output: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    col: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    weight_cache: pl.constexpr,
):
    a = pl.load(
        x, [row, 0], [m_tile, C2A_PROJ_K_TILE],
        valid_shape=[rows, C2A_PROJ_K_TILE], target_memory=pl.Mem.Mat,
    )
    b = pl.load(weight, [0, col], [C2A_PROJ_K_TILE, n_tile], target_memory=pl.Mem.Mat, cache=weight_cache)
    a_full = pl.set_validshape(a, m_tile, C2A_PROJ_K_TILE)
    acc = pl.matmul(a_full, b)
    for k in pl.pipeline(C2A_PROJ_K_TILE, D, C2A_PROJ_K_TILE, stage=2):
        a = pl.load(
            x, [row, k], [m_tile, C2A_PROJ_K_TILE],
            valid_shape=[rows, C2A_PROJ_K_TILE], target_memory=pl.Mem.Mat,
        )
        b = pl.load(weight, [k, col], [C2A_PROJ_K_TILE, n_tile], target_memory=pl.Mem.Mat, cache=weight_cache)
        a_full = pl.set_validshape(a, m_tile, C2A_PROJ_K_TILE)
        acc = pl.matmul_acc(acc, a_full, b)
    value = pl.set_validshape(acc, rows, n_tile)
    output = pl.store(value, [row, col], output)
    return output


@pl.jit.inline
def c2a_compressor_project(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    kv_out: pl.Tensor,
    score_out: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    weight_cache: pl.constexpr,
):
    """Project KV and gate with NZ BF16 weights and FP32 Cube output."""
    blocks = (num_tokens + m_tile - 1) // m_tile * (2 * HEAD_DIM // n_tile)
    workers = pl.max(pl.min(blocks, pl.system.available_cluster_count()), 1)
    with pl.spmd(workers, name_hint="proj_cmp"):
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, blocks, workers):
            row = block // (2 * HEAD_DIM // n_tile) * m_tile
            rows = pl.min(m_tile, num_tokens - row)
            for panel in pl.unroll(2 * HEAD_DIM // n_tile):
                if block % (2 * HEAD_DIM // n_tile) == panel:
                    col = panel % (HEAD_DIM // n_tile) * n_tile
                    if panel < HEAD_DIM // n_tile:
                        kv_out = _c2a_compressor_project_tile(
                            x, wkv, kv_out, row, col, rows, m_tile, n_tile, weight_cache,
                        )
                    else:
                        score_out = _c2a_compressor_project_tile(
                            x, wgate, score_out, row, col, rows, m_tile, n_tile, weight_cache,
                        )
    return kv_out, score_out



@pl.jit.inline(auto_scope=False)
def _pool_normalize(
    ck: pl.Tile[[512], pl.FP32, pl.Mem.Vec],
    cs: pl.Tile[[512], pl.FP32, pl.Mem.Vec],
    pk: pl.Tile[[512], pl.FP32, pl.Mem.Vec],
    ps: pl.Tile[[512], pl.FP32, pl.Mem.Vec],
    weight: pl.Tile[[512], pl.BF16, pl.Mem.Vec],
):
    rounded = pl.create_tile([512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    rms_inverse = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    output = pl.create_tile([512], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    rotated = pl.create_tile([512], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        # Order any preceding TMOV/vector stores into pk/ps before loading them.
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        for chunk in pl.hardware_loop(8):
            a = pl.reg.load(ps, chunk * 64, lanes=64)
            b = pl.reg.load(cs, chunk * 64, lanes=64)
            high = pl.reg.maximum(a, b, full)
            previous_delta = pl.reg.sub(a, high, full)
            a = pl.reg.exp(previous_delta, full)
            current_delta = pl.reg.sub(b, high, full)
            b = pl.reg.exp(current_delta, full)
            denom = pl.reg.add(a, b, full)
            previous_value = pl.reg.load(pk, chunk * 64, lanes=64)
            previous_weight = pl.reg.div(a, denom, full)
            av = pl.reg.mul(previous_value, previous_weight, full)
            current_value = pl.reg.load(ck, chunk * 64, lanes=64)
            current_weight = pl.reg.div(b, denom, full)
            bv = pl.reg.mul(current_value, current_weight, full)
            pooled = pl.reg.add(av, bv, full)
            pooled_bf = pl.reg.convert(pooled, dtype=pl.BF16, rounding="R", saturate=False)
            pooled_fp = pl.reg.convert(pooled_bf, dtype=pl.FP32)
            _rounded_written = pl.reg.store(rounded, chunk * 64, pooled_fp)
        pl.reg.mem_bar("VST_VLD")

    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        # Fold 512 columns to 256, then reduce the four 64-lane block sums.
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        partials = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for chunk in pl.hardware_loop(4):
            first = pl.reg.load(rounded, chunk * 64, lanes=64)
            second = pl.reg.load(rounded, 256 + chunk * 64, lanes=64)
            first_square = pl.reg.mul(first, first, full)
            second_square = pl.reg.mul(second, second, full)
            squares = pl.reg.add(first_square, second_square, full)
            partial = pl.reg.reduce_sum(squares, full, reassoc=True)
            partial = pl.reg.broadcast(partial, lanes=64, dtype=pl.FP32)
            slot_index = pl.cast(chunk, pl.UINT32)
            slot = pl.reg.compares(lane, slot_index, full, predicate="eq")
            partials = pl.reg.select(slot, partial, partials)
        active = pl.reg.active_mask(4, lanes=64)
        reduced = pl.reg.reduce_sum(partials, active, reassoc=True)
        reduced = pl.reg.broadcast(reduced, lanes=64, dtype=pl.FP32)
        mean_square = pl.reg.muls(reduced, 1.0 / 512.0, full)
        variance = pl.reg.adds(mean_square, 1e-06, full)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        reciprocal = pl.reg.div(one, variance, full)
        root = pl.reg.sqrt(reciprocal, full)
        negative_half_variance = pl.reg.muls(variance, -0.5, full)
        product = pl.reg.mul(negative_half_variance, root, full)
        three_halves = pl.reg.broadcast(1.5, lanes=64, dtype=pl.FP32)
        factor = pl.reg.mula(three_halves, product, root, full)
        inverse = pl.reg.mul(root, factor, full)
        negative_variance = pl.reg.muls(variance, -1.0, full)
        correction = pl.reg.mula(one, negative_variance, reciprocal, full)
        negative_inverse = pl.reg.muls(inverse, -1.0, full)
        error = pl.reg.mula(reciprocal, negative_inverse, inverse, full)
        correction = pl.reg.mula(correction, variance, error, full)
        correction = pl.reg.mul(correction, inverse, full)
        half = pl.reg.broadcast(0.5, lanes=64, dtype=pl.FP32)
        inv = pl.reg.mula(inverse, correction, half, full)
        variance_bits = pl.reg.interpret_cast(variance, dtype=pl.UINT32)
        is_infinite = pl.reg.compares(variance_bits, 2139095040, full, predicate="eq")
        zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        inv = pl.reg.select(is_infinite, zero, inv)
        _inverse_written = pl.reg.store(rms_inverse, 0, inv, full)
        pl.reg.mem_bar("VST_VLD")

    with pl.reg_scope():
        norm_full = pl.reg.full_mask(lanes=64)
        row_inverse = pl.reg.load(rms_inverse, 0, lanes=64)
        for chunk in pl.hardware_loop(8):
            value = pl.reg.load(rounded, chunk * 64, lanes=64)
            gamma_bf = pl.reg.load(weight, chunk * 64, lanes=64)
            gamma = pl.reg.convert(gamma_bf, dtype=pl.FP32)
            scaled_value = pl.reg.mul(value, row_inverse, norm_full)
            norm = pl.reg.mul(scaled_value, gamma, norm_full)
            bf = pl.reg.convert(norm, dtype=pl.BF16, rounding="R", saturate=False)
            _output_written = pl.reg.store(output, chunk * 64, bf)
            # Store the unrotated latent before rotating.
            _rotated_written = pl.reg.store(rotated, chunk * 64, bf)
    return (output, rotated)


@pl.jit.inline(auto_scope=False)
def _rotate_quantize(
    raw: pl.Tile[[512], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
):
    packed = pl.create_tile([256], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    factors = pl.create_tile([64], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    scale_storage = pl.create_tile([512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        # Order the preceding _pool_normalize stores into raw before loading the RoPE tail.
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        lower = pl.reg.active_mask(32, lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        rope_bf = pl.reg.load(raw, 448, lanes=64)
        value = pl.reg.convert(rope_bf, dtype=pl.FP32)
        even, odd = pl.reg.dintlv(value, value, full)
        cosv = pl.reg.gather(cosine, lane, lower)
        sinv = pl.reg.gather(sine, lane, lower)
        even_cos = pl.reg.mul(even, cosv, lower)
        odd_sin = pl.reg.mul(odd, sinv, lower)
        real = pl.reg.sub(even_cos, odd_sin, lower)
        even_sin = pl.reg.mul(even, sinv, lower)
        odd_cos = pl.reg.mul(odd, cosv, lower)
        imag = pl.reg.add(even_sin, odd_cos, lower)
        interleaved, unused = pl.reg.intlv(real, imag, full)
        bf = pl.reg.convert(interleaved, dtype=pl.BF16, rounding="R", saturate=False)
        _raw_written = pl.reg.store(raw, 448, bf)
        pl.reg.mem_bar("VST_VLD")
        for chunk in pl.hardware_loop(8):
            bf_values = pl.reg.load(raw, chunk * 64, lanes=64)
            values = pl.reg.convert(bf_values, dtype=pl.FP32)
            # Unsigned BF16 magnitudes reduce in groups of sixteen.
            magnitude_bits = pl.reg.interpret_cast(bf_values, dtype=pl.UINT16)
            mask16 = pl.reg.full_mask(lanes=64)
            sign_mask = pl.reg.broadcast(32767, lanes=64, dtype=pl.UINT16)
            magnitude_bits = pl.reg.bitwise_and(magnitude_bits, sign_mask, mask16)
            group_maximum = pl.reg.reduce_max(magnitude_bits, mask16, group_size=16)
            repeated_maximum = pl.reg.group_broadcast(group_maximum, lanes=64)
            bf_maximum = pl.reg.interpret_cast(repeated_maximum, dtype=pl.BF16)
            maximum = pl.reg.convert(bf_maximum, dtype=pl.FP32)
            raw_scale = pl.reg.muls(maximum, 1.0 / 6.0, full)
            scale = pl.reg.maximums(raw_scale, 0.001953125, full)
            scale = pl.reg.minimums(scale, 448.0, full)
            stored_scale = pl.reg.convert(scale, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
            rounded_scale = pl.reg.convert(stored_scale, dtype=pl.FP32)
            _scale_written = pl.reg.store(scale_storage, chunk * 64, rounded_scale)
            normalized = pl.reg.div(values, rounded_scale, full)
            magnitude = pl.reg.abs(normalized, full)
            codes = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
            # Strict E2M1 midpoint comparisons (RoundEven=false).
            selected = pl.reg.compares(magnitude, 0.25, full, predicate="gt")
            code_one = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
            codes = pl.reg.select(selected, code_one, codes)
            selected = pl.reg.compares(magnitude, 0.75, full, predicate="gt")
            code_two = pl.reg.broadcast(2, lanes=64, dtype=pl.INT32)
            codes = pl.reg.select(selected, code_two, codes)
            selected = pl.reg.compares(magnitude, 1.25, full, predicate="gt")
            code_three = pl.reg.broadcast(3, lanes=64, dtype=pl.INT32)
            codes = pl.reg.select(selected, code_three, codes)
            selected = pl.reg.compares(magnitude, 1.75, full, predicate="gt")
            code_four = pl.reg.broadcast(4, lanes=64, dtype=pl.INT32)
            codes = pl.reg.select(selected, code_four, codes)
            selected = pl.reg.compares(magnitude, 2.5, full, predicate="gt")
            code_five = pl.reg.broadcast(5, lanes=64, dtype=pl.INT32)
            codes = pl.reg.select(selected, code_five, codes)
            selected = pl.reg.compares(magnitude, 3.5, full, predicate="gt")
            code_six = pl.reg.broadcast(6, lanes=64, dtype=pl.INT32)
            codes = pl.reg.select(selected, code_six, codes)
            selected = pl.reg.compares(magnitude, 5.0, full, predicate="gt")
            code_seven = pl.reg.broadcast(7, lanes=64, dtype=pl.INT32)
            codes = pl.reg.select(selected, code_seven, codes)
            bits = pl.reg.interpret_cast(normalized, dtype=pl.INT32)
            sign_shifted = pl.reg.shift_rights(bits, 28, full)
            sign_mask32 = pl.reg.broadcast(8, lanes=64, dtype=pl.INT32)
            sign = pl.reg.bitwise_and(sign_shifted, sign_mask32, full)
            codes = pl.reg.bitwise_or(codes, sign, full)
            even_code, odd_code = pl.reg.dintlv(codes, codes, full)
            high_nibble = pl.reg.shift_lefts(odd_code, 4, lower)
            byte_code = pl.reg.bitwise_or(even_code, high_nibble, lower)
            bytes8 = pl.reg.convert(byte_code, dtype=pl.INT8, saturate=False)
            bytes8 = pl.reg.interpret_cast(bytes8, dtype=pl.UINT8)
            _packed_written = pl.reg.store(packed, chunk * 32, bytes8, lower)
        pl.reg.mem_bar("VST_VLD")
        group_indices = pl.reg.shift_lefts(lane, 4, full)
        group_scale = pl.reg.gather(scale_storage, group_indices, lower)
        group_code = pl.reg.convert(group_scale, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
        _factors_written = pl.reg.store(factors, 0, pl.reg.interpret_cast(group_code, dtype=pl.UINT8), lower)
    return (packed, factors)


@pl.jit.inline(auto_scope=False)
def _store_c2a_latent(rotated: pl.Tile[[512], pl.BF16, pl.Mem.Vec], cosine: pl.Tensor, sine: pl.Tensor,
                      token: pl.Scalar[pl.INDEX], target: pl.Scalar[pl.INDEX], cache_flat: pl.Tensor):
    cosine_row = pl.load(cosine, [token, 0], [1, 32], target_memory=pl.Mem.Vec)
    cosv = pl.reshape(cosine_row, [32])
    sine_row = pl.load(sine, [token, 0], [1, 32], target_memory=pl.Mem.Vec)
    sinv = pl.reshape(sine_row, [32])
    payload, factors = _rotate_quantize(rotated, cosv, sinv)
    payload_row = pl.reshape(payload, [1, 256])
    pl.store(payload_row, [target, 0], cache_flat)
    factor_tile = pl.reshape(factors, [1, 64])
    factor_row = pl.tile.slice(factor_tile, [1, 32], [0, 0])
    pl.store(factor_row, [target, 256], cache_flat)


@pl.jit.incore
def _c2a_compress(
    kv_proj: pl.Tensor,
    score_proj: pl.Tensor,
    position_ids: pl.Tensor,
    norm_weight: pl.Tensor,
    query_start_loc: pl.Tensor,
    token_to_req_indices: pl.Tensor,
    state_block_table: pl.Tensor,
    slots: pl.Tensor,
    slot_last: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    state_cache: pl.InOut[pl.Tensor],
    latent: pl.InOut[pl.Tensor],
    cache: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    num_state_blocks: pl.Scalar[pl.INT32],
    phase_begin: pl.constexpr,
    phase_end: pl.constexpr,
    partition: pl.constexpr,
):
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    requests = pl.tensor.dim(state_block_table, 0)
    state_flat = state_cache
    cache_flat = cache
    weight_row = pl.load(norm_weight, [0], [512], target_memory=pl.Mem.Vec)
    gamma = pl.reshape(weight_row, [512])
    for phase in pl.range(phase_begin, phase_end):
        for request in pl.range(requests + 2):
            block = -1
            start = 0
            end = pl.cast(num_tokens, pl.INDEX)
            if request < requests:
                block_id = pl.tensor.read(state_block_table, [request, 0])
                block = pl.cast(block_id, pl.INDEX)
                request_start = pl.tensor.read(query_start_loc, [request])
                start = pl.cast(request_start, pl.INDEX)
                request_end = pl.tensor.read(query_start_loc, [request + 1])
                end = pl.cast(request_end, pl.INDEX)
            elif request == requests:
                prefix_end = pl.tensor.read(query_start_loc, [0])
                end = pl.cast(prefix_end, pl.INDEX)
            else:
                suffix_start = pl.tensor.read(query_start_loc, [requests])
                start = pl.cast(suffix_start, pl.INDEX)
            valid_block = block >= 0 and block < num_state_blocks
            owner = request % workers
            if valid_block:
                owner = block % workers
            if partition == "token":
                owner = request % workers
            start = pl.max(start, 0)
            end = pl.min(end, num_tokens)
            if owner == worker:
                begin = start
                if phase == 1:
                    begin = pl.max(start, end - 4)
                for token in pl.range(begin, end):
                    position = pl.tensor.read(position_ids, [token])
                    req = pl.tensor.read(token_to_req_indices, [token])
                    valid = valid_block and req == request and (position >= 0)
                    if phase == 0:
                        if valid and position % 2 == 1:
                            current_kv_row = pl.load(kv_proj, [token, 0], [1, 512], target_memory=pl.Mem.Vec)
                            ck = pl.reshape(current_kv_row, [512])
                            current_score_row = pl.load(score_proj, [token, 0], [1, 512], target_memory=pl.Mem.Vec)
                            cs = pl.reshape(current_score_row, [512])
                            pk = pl.create_tile([512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                            ps = pl.create_tile([512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                            if token > start:
                                previous_kv_row = pl.load(kv_proj, [token - 1, 0], [1, 512], target_memory=pl.Mem.Vec)
                                pk = pl.reshape(previous_kv_row, [512])
                                previous_score_row = pl.load(
                                    score_proj, [token - 1, 0], [1, 512],
                                    target_memory=pl.Mem.Vec,
                                )
                                ps = pl.reshape(previous_score_row, [512])
                            else:
                                history = block * 4 + (position - 1) % 4
                                history_kv_row = pl.load(state_flat, [history, 0], [1, 512], target_memory=pl.Mem.Vec)
                                pk = pl.reshape(history_kv_row, [512])
                                history_score_row = pl.load(
                                    state_flat, [history, 512], [1, 512],
                                    target_memory=pl.Mem.Vec,
                                )
                                ps = pl.reshape(history_score_row, [512])
                            pooled, rotated = _pool_normalize(ck, cs, pk, ps, gamma)
                            latent_row = pl.reshape(pooled, [1, 512])
                            pl.store(latent_row, [token, 0], latent)
                            target = pl.tensor.read(slots, [token])
                            if partition == "token":
                                if target >= 0:
                                    if target < pl.tensor.dim(slot_last, 0):
                                        last = pl.tensor.read(slot_last, [target])
                                        if last != pl.cast(token, pl.INT32):
                                            target = pl.cast(-1, pl.INT64)
                                    else:
                                        target = pl.cast(-1, pl.INT64)
                            else:
                                for future in pl.range(token + 1, num_tokens):
                                    future_slot = pl.tensor.read(slots, [future])
                                    same_slot = future_slot == target
                                    if same_slot and target >= 0:
                                        future_req = pl.tensor.read(token_to_req_indices, [future])
                                        future_pos = pl.tensor.read(position_ids, [future])
                                        if (
                                            future_req >= 0
                                            and future_req < requests
                                            and (future_pos >= 0)
                                            and (future_pos % 2 == 1)
                                        ):
                                            future_block = pl.tensor.read(state_block_table, [future_req, 0])
                                            future_start = pl.tensor.read(query_start_loc, [future_req])
                                            future_end = pl.tensor.read(query_start_loc, [future_req + 1])
                                            if (
                                                future_block >= 0
                                                and future_block < num_state_blocks
                                                and (future >= future_start)
                                                and (future < future_end)
                                            ):
                                                target = pl.cast(-1, pl.INT64)
                            if target >= 0:
                                _store_c2a_latent(rotated, cosine, sine, token, target, cache_flat)
                        else:
                            zero = pl.tile.full([1, 512], dtype=pl.BF16, value=0.0)
                            pl.store(zero, [token, 0], latent)
                    elif valid:
                        row = block * 4 + position % 4
                        kv = pl.load(kv_proj, [token, 0], [1, 512], target_memory=pl.Mem.Vec)
                        score = pl.load(score_proj, [token, 0], [1, 512], target_memory=pl.Mem.Vec)
                        pl.store(kv, [row, 0], state_flat)
                        pl.store(score, [row, 512], state_flat)
    return state_cache, latent, cache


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
    """Pool spans by request or token partition and publish the latest state slots."""
    active_tokens = pl.cast(num_tokens, pl.INT32)
    blocks = pl.cast(pl.tensor.dim(state_cache, 0), pl.INT32)
    requests = pl.tensor.dim(state_block_table, 0)
    tokens = pl.tensor.dim(kv_proj, 0)
    # Each request can add both a leading and a trailing partial four-position span.
    groups = (tokens + 3) // 4 + 2 * requests
    mapped_starts = pl.create_tensor([groups + 1], dtype=pl.INT32)
    mapped_requests = pl.create_tensor([tokens], dtype=pl.INT32)
    mapped_blocks = pl.create_tensor([groups, 1], dtype=pl.INT32)
    native_blocks = pl.tensor.dim(state_cache, 0) * (STATE_CAPACITY // 4)
    native_state = pl.reshape(state_cache, [native_blocks, 4, STATE_WIDTH])
    with pl.spmd(1, name_hint="c2a_four_slot_requests"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, tokens):
            pl.write(mapped_requests, [row], pl.cast(-1, pl.INT32))
        for group in pl.range(groups):
            pl.write(mapped_starts, [group], active_tokens)
            pl.write(mapped_blocks, [group, 0], pl.cast(-1, pl.INT32))
        pl.write(mapped_starts, [groups], active_tokens)
        count = pl.cast(0, pl.INT32)
        for request in pl.range(requests):
            start = pl.max(pl.min(pl.read(query_start_loc, [request]), active_tokens), 0)
            end = pl.max(pl.min(pl.read(query_start_loc, [request + 1]), active_tokens), start)
            if start < end:
                first_position = pl.max(pl.read(position_ids, [start]), 0)
                offset = first_position % 4
                chunks = (end - start + offset + 3) // 4
                block = pl.read(state_block_table, [request, 0])
                for chunk in pl.range(chunks):
                    begin = start + pl.max(chunk * 4 - offset, 0)
                    limit = pl.min(start + (chunk + 1) * 4 - offset, end)
                    position = first_position + begin - start
                    native_block = pl.cast(-1, pl.INT32)
                    if block >= 0 and block < blocks:
                        ring_group = position // 4 % (STATE_CAPACITY // 4)
                        native_block = pl.cast(block * (STATE_CAPACITY // 4) + ring_group, pl.INT32)
                    pl.write(mapped_starts, [count], pl.cast(begin, pl.INT32))
                    pl.write(mapped_starts, [count + 1], pl.cast(limit, pl.INT32))
                    pl.write(mapped_blocks, [count, 0], native_block)
                    for token in pl.range(begin, limit):
                        if pl.read(token_to_req_indices, [token]) == request:
                            pl.write(mapped_requests, [token], count)
                    count = pl.cast(count + 1, pl.INT32)
    workers = pl.max(pl.min(pl.tensor.dim(state_block_table, 0), pl.system.available_cluster_count()), 1)
    native_count = pl.cast(native_blocks, pl.INT32)
    native_rows = native_blocks * 4
    native_flat = pl.reshape(native_state, [native_rows, STATE_WIDTH])
    cache_blocks = pl.tensor.dim(cache, 0)
    cache_rows = cache_blocks * C2A_STORAGE_ROWS
    cache_flat = pl.reshape(cache, [cache_rows, COMPRESSED_CACHE_BYTES])
    completed = pl.system.task_invalid()
    if partition == "token":
        token_workers = pl.max(1, pl.min(pl.min((active_tokens + 15) // 16, 64), pl.system.available_aiv_count()))
        slot_last = pl.create_tensor([cache_rows], dtype=pl.INT32)
        with pl.spmd(1, name_hint="c2a_slot_last") as slot_ready:
            slot_worker = pl.tile.get_block_idx()
            for request in pl.range(slot_worker, requests):
                start = pl.max(pl.min(pl.read(query_start_loc, [request]), active_tokens), 0)
                end = pl.max(pl.min(pl.read(query_start_loc, [request + 1]), active_tokens), start)
                block = pl.read(state_block_table, [request, 0])
                valid_block = block >= 0 and block < blocks
                if valid_block and start < end:
                    first_position = pl.read(position_ids, [start])
                    last_position = pl.read(position_ids, [end - 1])
                    if (
                        first_position >= 0
                        and last_position - first_position == end - start - 1
                    ):
                        first_odd = start + (first_position + 1) % 2
                        for token in pl.range(first_odd, end, 2):
                            if pl.read(token_to_req_indices, [token]) == request:
                                target = pl.read(slots, [token])
                                if target >= 0 and target < cache_rows:
                                    pl.write(slot_last, [target], pl.cast(token, pl.INT32))
                    else:
                        for token in pl.range(start, end):
                            token_position = pl.read(position_ids, [token])
                            req = pl.read(token_to_req_indices, [token])
                            if req == request and token_position >= 0 and token_position % 2 == 1:
                                target = pl.read(slots, [token])
                                if target >= 0 and target < cache_rows:
                                    pl.write(slot_last, [target], pl.cast(token, pl.INT32))
        with pl.spmd(token_workers, name_hint="c2a_compress", deps=[slot_ready]) as pooled:
            pooled_state, pooled_latent, pooled_cache = _c2a_compress(
                kv_proj, score_proj, position_ids, norm_weight,
                mapped_starts, mapped_requests, mapped_blocks,
                slots, slot_last, cosine, sine,
                native_flat, latent,
                cache_flat, active_tokens, native_count,
                phase_begin=0, phase_end=1, partition="token",
            )
        state_workers = pl.max(1, pl.min(native_rows, 64))
        # Pooling reads historical slots before state commit overwrites them.
        with pl.spmd(state_workers, name_hint="c2a_state_commit", deps=[pooled]) as branch_completed:
            commit_worker = pl.tile.get_block_idx()
            for state_row in pl.range(commit_worker, native_rows, state_workers):
                found = pl.cast(0, pl.INT32)
                for reverse_group in pl.range(groups):
                    commit_group = groups - 1 - reverse_group
                    commit_block = pl.read(mapped_blocks, [commit_group, 0])
                    if found == 0 and commit_block == state_row // 4:
                        commit_start = pl.max(0, pl.read(mapped_starts, [commit_group]))
                        commit_end = pl.min(active_tokens, pl.read(mapped_starts, [commit_group + 1]))
                        for commit_offset in pl.range(commit_end - commit_start):
                            commit_token = commit_end - 1 - commit_offset
                            commit_position = pl.read(position_ids, [commit_token])
                            commit_request = pl.read(mapped_requests, [commit_token])
                            valid_request = found == 0 and commit_request == commit_group
                            valid_position = commit_position >= 0 and commit_position % 4 == state_row % 4
                            if valid_request and valid_position:
                                commit_kv = pl.load(kv_proj, [commit_token, 0], [1, HEAD_DIM])
                                commit_score = pl.load(score_proj, [commit_token, 0], [1, HEAD_DIM])
                                pl.store(commit_kv, [state_row, 0], pooled_state)
                                pl.store(commit_score, [state_row, HEAD_DIM], pooled_state)
                                found = pl.cast(1, pl.INT32)
        completed = branch_completed
    else:
        with pl.spmd(workers, name_hint="c2a_compress") as branch_completed:
            _c2a_compress(
                kv_proj, score_proj, position_ids, norm_weight,
                mapped_starts, mapped_requests, mapped_blocks,
                slots, slots, cosine, sine,
                native_flat, latent,
                cache_flat, active_tokens, native_count,
                phase_begin=0, phase_end=2, partition="request",
            )
        completed = branch_completed
    return completed


@pl.jit.inline(auto_scope=False)
def prefill_c2a_compressor(
    hidden: pl.Tensor, wkv: pl.Tensor, wgate: pl.Tensor, gamma: pl.Tensor,
    query_start: pl.Tensor, positions: pl.Tensor, request_ids: pl.Tensor,
    state_table: pl.Tensor, state: pl.Tensor, slots: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, cache: pl.Tensor, count: pl.Scalar[pl.INT32],
):
    """Project and pool a complete prefill sequence, retaining the latent for index-key publication."""
    capacity = pl.tensor.dim(positions, 0)
    full_hidden = pl.reshape(hidden, [capacity, D])
    values = pl.create_tensor([capacity, HEAD_DIM], dtype=pl.FP32)
    scores = pl.create_tensor([capacity, HEAD_DIM], dtype=pl.FP32)
    if count > 0 and count % PREFILL_PROJ_WAVE_ROWS == 0:
        c2a_compressor_project(
            full_hidden, wkv, wgate, values, scores, count, m_tile=256, n_tile=256, weight_cache=pl.CachePolicy.DEFAULT,
        )
    else:
        c2a_compressor_project(
            full_hidden, wkv, wgate, values, scores, count,
            m_tile=C2A_PROJ_M_TILE, n_tile=128, weight_cache=pl.CachePolicy.DEFAULT,
        )
    latent = pl.create_tensor([capacity, HEAD_DIM], dtype=pl.BF16)
    published = c2a_compressor_publish(
        values, scores, query_start, positions, request_ids, state_table, state, gamma, latent, count,
        cos, sin, slots, cache, partition="token",
    )
    return latent, published


@pl.jit.inline(auto_scope=False)
def _c2a_tail_row(row: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX]):
    segment = row // width
    owner = pl.min(segment, 2 * CP_SIZE - 1 - segment)
    tail_side = segment // CP_SIZE
    end = pl.min(count, (segment + 1) * width)
    return (owner * 2 + tail_side + 1) * STATE_CAPACITY - (end - row)


@pl.jit.inline(auto_scope=False)
def cp_compress_c2(
    hidden: pl.Tensor[[LOCAL_T_DYN, D], pl.BF16],
    wkv: pl.Tensor,
    wgate: pl.Tensor,
    gamma: pl.Tensor,
    positions: pl.Tensor,
    state_table: pl.Tensor,
    state: pl.Tensor,
    slots: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    cache: pl.Tensor,
    restore: pl.Tensor[[T_DYN], pl.INT32],
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    base: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    tail_epoch: pl.Scalar[pl.INT32],
    pooled_epoch: pl.Scalar[pl.INT32],
    local_count: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32],
):
    """Pool on the owner of each odd position; exchange predecessor and state tails losslessly."""
    global_capacity = pl.tensor.dim(restore, 0)
    width = pl.cast((count + 2 * CP_SIZE - 1) // (2 * CP_SIZE), pl.INDEX)
    max_width = (global_capacity + 2 * CP_SIZE - 1) // (2 * CP_SIZE)
    half = (max_width + 1) // 2
    head = pl.max(0, pl.min(width, count - rank * width))
    tail_count = local_count - head
    local_rows = pl.tensor.dim(hidden, 0)
    local_hidden = pl.reshape(hidden, [local_rows, D])
    values = pl.create_tensor([local_rows, HEAD_DIM], dtype=pl.FP32)
    scores = pl.create_tensor([local_rows, HEAD_DIM], dtype=pl.FP32)
    c2a_compressor_project(
        local_hidden, wkv, wgate, values, scores, local_count,
        m_tile=C2A_PROJ_M_TILE, n_tile=128, weight_cache=pl.CachePolicy.DEFAULT,
    )
    local_tails = pl.create_tensor([2 * STATE_CAPACITY, 4 * HEAD_DIM], dtype=pl.BF16)
    with pl.spmd(pl.min(2 * STATE_CAPACITY, pl.system.available_aiv_count()), name_hint="c2a_pack_cp_tails"):
        worker = pl.tile.get_block_idx()
        for slot in pl.range(worker, 2 * STATE_CAPACITY, pl.tile.get_block_num()):
            row = head - STATE_CAPACITY + slot
            valid = row >= 0
            if slot >= STATE_CAPACITY:
                row = head + tail_count - 2 * STATE_CAPACITY + slot
                valid = row >= head
            if valid:
                v = pl.load(values, [row, 0], [1, HEAD_DIM])
                s = pl.load(scores, [row, 0], [1, HEAD_DIM])
                pl.store(pl.reinterpret_view(v, pl.BF16), [slot, 0], local_tails)
                pl.store(pl.reinterpret_view(s, pl.BF16), [slot, 2 * HEAD_DIM], local_tails)
            else:
                local_tails[slot:slot + 1, :] = pl.full([1, 4 * HEAD_DIM], dtype=pl.BF16, value=0.0)
    tail_storage = pl.create_tensor([CP_SIZE * 2 * STATE_CAPACITY, 4 * HEAD_DIM], dtype=pl.BF16)
    tails, tails_ready = prefill_cp_gather_rows(local_tails, window, arrived, tail_storage, base, rank, CP_SIZE * 2 * STATE_CAPACITY,
                                                 tail_epoch, CP_SIZE, 4 * HEAD_DIM)
    local = pl.create_tensor([2 * half, HEAD_DIM], dtype=pl.BF16)
    sr = pl.reshape(state, [pl.tensor.dim(state, 0) * STATE_CAPACITY, 2 * HEAD_DIM])
    workers = pl.max(1, pl.min(2 * half, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="c2a_cp_local_pool", deps=[tails_ready]) as pooled:
        block = pl.read(state_table, [0, 0])
        worker = pl.tile.get_block_idx()
        weight = pl.reshape(pl.load(gamma, [0], [HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
        for pair in pl.range(worker, 2 * half, workers):
            segment = pl.cast(rank, pl.INDEX)
            local_start = pl.cast(0, pl.INDEX)
            length = head
            if pair >= half:
                segment = 2 * CP_SIZE - 1 - rank
                local_start = head
                length = tail_count
            within = (pair % half) * 2
            local_row = local_start + within
            row = segment * width + within
            result = pl.tile.full([HEAD_DIM], dtype=pl.BF16, value=0.0)
            if within < length and block >= 0 and block < pl.tensor.dim(state, 0):
                position = pl.cast(pl.read(positions, [row]), pl.INDEX)
                if position % 2 == 0:
                    within = within + 1
                    row = row + 1
                    local_row = local_row + 1
                    position = position + 1
                if within < length and position >= 0:
                    ck = pl.reshape(pl.load(values, [local_row, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
                    cs = pl.reshape(pl.load(scores, [local_row, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
                    pk = pl.create_tile([1, HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    ps = pl.create_tile([1, HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    if within > 0:
                        pk = pl.load(values, [local_row - 1, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                        ps = pl.load(scores, [local_row - 1, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                    elif row > 0:
                        source = _c2a_tail_row(row - 1, width, count)
                        pkw = pl.load(tails, [source, 0], [1, 2 * HEAD_DIM], target_memory=pl.Mem.Vec)
                        psw = pl.load(tails, [source, 2 * HEAD_DIM], [1, 2 * HEAD_DIM], target_memory=pl.Mem.Vec)
                        pk = pl.reinterpret_view(pkw, pl.FP32)
                        ps = pl.reinterpret_view(psw, pl.FP32)
                    else:
                        source = block * STATE_CAPACITY + (position - 1) % STATE_CAPACITY
                        pk = pl.load(sr, [source, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                        ps = pl.load(sr, [source, HEAD_DIM], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                    result, _rotated = _pool_normalize(ck, cs, pl.reshape(pk, [HEAD_DIM]), pl.reshape(ps, [HEAD_DIM]), weight)
            pl.store(pl.reshape(result, [1, HEAD_DIM]), [pair, 0], local)
    group_storage = pl.create_tensor([CP_SIZE * 2 * half, HEAD_DIM], dtype=pl.BF16)
    full, gathered = prefill_cp_gather_rows(local, window, arrived, group_storage, base, rank, CP_SIZE * 2 * half,
                                              pooled_epoch, CP_SIZE, HEAD_DIM)
    latent = pl.create_tensor([global_capacity, HEAD_DIM], dtype=pl.BF16)
    flat = pl.reshape(cache, [pl.tensor.dim(cache, 0) * C2A_STORAGE_ROWS, COMPRESSED_CACHE_BYTES])
    with pl.spmd(workers, name_hint="c2a_cp_publish_pairs", deps=[gathered]) as published:
        block = pl.read(state_table, [0, 0])
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, global_capacity, workers):
            value = pl.tile.full([HEAD_DIM], dtype=pl.BF16, value=0.0)
            if row < count and block >= 0 and block < pl.tensor.dim(state, 0):
                position = pl.cast(pl.read(positions, [row]), pl.INDEX)
                if position >= 0 and position % 2 == 1:
                    segment = row // width
                    owner = pl.min(segment, 2 * CP_SIZE - 1 - segment)
                    index = (owner * 2 + segment // CP_SIZE) * half + (row % width) // 2
                    value = pl.reshape(pl.load(full, [index, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
                    target = pl.read(slots, [row])
                    if target >= 0:
                        for future in pl.range(row + 2, count, 2):
                            if pl.read(slots, [future]) == target:
                                target = pl.cast(-1, pl.INT64)
                    pl.store(pl.reshape(value, [1, HEAD_DIM]), [row, 0], latent)
                    if target >= 0:
                        _store_c2a_latent(value, cos, sin, row, target, flat)
                else:
                    pl.store(pl.reshape(value, [1, HEAD_DIM]), [row, 0], latent)
            else:
                pl.store(pl.reshape(value, [1, HEAD_DIM]), [row, 0], latent)
    tail_rows = pl.min(count, STATE_CAPACITY)
    tail_workers = pl.max(1, pl.min(tail_rows, pl.system.available_aiv_count()))
    with pl.spmd(tail_workers, name_hint="c2a_cp_commit_tail", deps=[pooled, published]) as committed:
        block = pl.read(state_table, [0, 0])
        worker = pl.tile.get_block_idx()
        for offset in pl.range(worker, tail_rows, pl.tile.get_block_num()):
            row = count - 1 - offset
            position = pl.cast(pl.read(positions, [row]), pl.INDEX)
            if position >= 0 and block >= 0 and block < pl.tensor.dim(state, 0):
                source = _c2a_tail_row(row, width, count)
                words = pl.load(tails, [source, 0], [1, 4 * HEAD_DIM])
                pl.store(pl.reinterpret_view(words, pl.FP32), [block * STATE_CAPACITY + position % STATE_CAPACITY, 0], sr)
    complete = pl.system.task_dummy(deps=[committed, published])
    return latent, complete


@pl.jit
def c1a_compressor_test(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    weight: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    cosine: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sine: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    latent: pl.InOut[pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16]],
    cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Validate C1A projection, latent retention, and packed cache publication."""
    tokens = pl.tensor.dim(x, 0)
    projected = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    c1a_compressor_project(
        x, weight, projected, num_tokens, m_tile=C1A_PROJ_M_TILE, n_tile=C1A_PROJ_N_TILE,
        k_tile=C1A_PROJ_K_TILE, row_tiles_per_group=2, weight_cache=pl.CachePolicy.DEFAULT,
    )
    c1a_compressor_publish(projected, norm_weight, latent, cosine, sine, slots, cache, num_tokens)
    return latent, cache


@pl.jit
def c2a_compressor_test(
    kv: pl.Tensor[[8, HEAD_DIM], pl.FP32],
    score: pl.Tensor[[8, HEAD_DIM], pl.FP32],
    positions: pl.Tensor[[8], pl.INT32],
    request_ids: pl.Tensor[[8], pl.INT32],
    query_starts: pl.Tensor[[16], pl.INT32],
    state_blocks: pl.Tensor[[8], pl.INT32],
    slots: pl.Tensor[[8], pl.INT64],
    norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    cosine: pl.Tensor[[8, ROPE_DIM // 2], pl.FP32],
    sine: pl.Tensor[[8, ROPE_DIM // 2], pl.FP32],
    state_cache: pl.InOut[pl.Tensor[[3, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    latent: pl.InOut[pl.Tensor[[8, HEAD_DIM], pl.BF16]],
    cache: pl.InOut[pl.Tensor[[4, C2A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
):
    """Validate compact page publication and the retained speculative state ring."""
    state_table = pl.reshape(state_blocks, [8, 1])
    c2a_compressor_publish(
        kv, score, query_starts, positions, request_ids, state_table,
        state_cache, norm_weight, latent, pl.cast(6, pl.INT32),
        cosine, sine, slots, cache, partition="request",
    )
    return state_cache, latent, cache


def golden_c1a_compressor(
    x: torch.Tensor,
    wkv: torch.Tensor,
    norm_weight: torch.Tensor,
) -> torch.Tensor:
    """Compute C1A projection with K-tile FP32 accumulation followed by RMSNorm."""
    weight = unpack_bf16_nz(wkv).float()
    source = x.float()
    projected = torch.zeros((*x.shape[:-1], weight.shape[-1]), dtype=torch.float32, device=x.device)
    for begin in range(0, x.shape[-1], C1A_PROJ_K_TILE):
        end = begin + C1A_PROJ_K_TILE
        projected.add_(torch.matmul(source[..., begin:end], weight[begin:end]))
    projected = projected.to(x.dtype)
    return golden_rms_norm(projected, norm_weight)


def golden_c2a_compressor(
    x: torch.Tensor,
    query_start_loc: torch.Tensor,
    position_ids: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    state_block_table: torch.Tensor,
    state_cache: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute C2A compression with request-owned FP32 ring state.

    Query boundaries count valid packed tokens; any tensor tail is padding.
    Negative/out-of-range request or block indices suppress state access and
    publication. Valid chunks contain consecutive absolute positions.
    """
    kv = torch.matmul(x.float(), unpack_bf16_nz(wkv).float())
    score = torch.matmul(x.float(), unpack_bf16_nz(wgate).float())
    latent = torch.zeros_like(kv, dtype=x.dtype)
    publish = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    blocks, capacity, width = state_cache.shape
    if capacity < 1 or width != 2 * kv.shape[-1] or state_cache.dtype != torch.float32:
        raise ValueError("state_cache must be FP32 [blocks, positive capacity, 2 * head_dim]")
    head_dim = kv.shape[-1]
    for request in range(state_block_table.shape[0]):
        start = int(query_start_loc[request])
        end = min(int(query_start_loc[request + 1]), x.shape[0])
        block = int(state_block_table[request, 0])
        if start >= end or not 0 <= block < blocks:
            continue
        for token in range(start, end):
            position = int(position_ids[token])
            if int(token_to_req_indices[token]) != request or position < 0:
                continue
            if position % 2:
                if token > start:
                    previous_kv, previous_score = kv[token - 1], score[token - 1]
                else:
                    previous = state_cache[block, (position - 1) % capacity]
                    previous_kv, previous_score = previous[:head_dim], previous[head_dim:]
                pair_kv = torch.stack((previous_kv, kv[token]))
                pair_score = torch.stack((previous_score, score[token]))
                pooled = (pair_kv * pair_score.softmax(dim=0)).sum(dim=0)
                latent[token] = golden_rms_norm(pooled.to(x.dtype), norm_weight)
                publish[token] = True
        for token in range(max(start, end - capacity), end):
            position = int(position_ids[token])
            if int(token_to_req_indices[token]) == request and position >= 0:
                state_cache[block, position % capacity, :head_dim] = kv[token]
                state_cache[block, position % capacity, head_dim:] = score[token]
    return latent, publish


def _golden_compressor_cache(values, *, round_to_even):
    from qkv_proj_rope import golden_rope_tail
    from quant import pack_quantized_cache, quantize_mxfp4_cache

    published = values["slots"] >= 0
    rotated = golden_rope_tail(values["latent"][published], values["cosine"][published], values["sine"][published])
    payload, factors = quantize_mxfp4_cache(rotated, 16, "e4m3", round_to_even=round_to_even)
    flat = values["cache"].view(-1, COMPRESSED_CACHE_BYTES)
    flat[values["slots"][published]] = pack_quantized_cache(payload, factors)


def golden_c1a_compressor_test(values):
    """Project, normalize, and publish the active C1A rows."""
    active = int(values["num_tokens"])
    latent = golden_c1a_compressor(values["x"][:active], values["weight"], values["norm_weight"])
    values["latent"][:active].copy_(latent)
    _golden_compressor_cache(values, round_to_even=True)


def golden_c2a_state_feedback(values, *, start_position, accepted):
    """Publish the C2A fixture and check the retained speculative predecessor."""
    from quant import pack_bf16_nz

    weight = pack_bf16_nz(torch.eye(HEAD_DIM, dtype=torch.bfloat16))
    gate = torch.zeros_like(weight)
    latent, _publish = golden_c2a_compressor(
        values["kv"].bfloat16(), values["query_starts"], values["positions"],
        values["request_ids"], values["state_blocks"].unsqueeze(1), values["state_cache"],
        weight, gate, values["norm_weight"],
    )
    values["latent"].copy_(latent)
    _golden_compressor_cache(values, round_to_even=False)

    next_position = start_position + accepted
    if next_position % 2:
        block = int(values["state_blocks"][0])
        predecessor = next_position - 1
        retained = values["state_cache"][block, predecessor % STATE_CAPACITY]
        accepted_row = accepted - 1
        required = torch.cat((values["kv"][accepted_row], values["score"][accepted_row]))
        if not torch.equal(retained, required):
            raise ValueError(f"Golden state cache did not retain accepted predecessor position {predecessor}")


def build_c1a_compressor_specs():
    """Build two projection tiles, skipped slots, and padded output rows."""
    from golden import ScalarSpec, TensorSpec
    from quant import pack_bf16_nz

    generator = torch.Generator().manual_seed(41)
    active = C1A_PROJ_M_TILE + 1
    capacity = active + 7
    x = torch.randn(capacity, D, generator=generator).bfloat16()
    weight = torch.randn(D, HEAD_DIM, generator=generator).mul_(D ** -0.5).bfloat16()
    positions = torch.arange(capacity, dtype=torch.float32) + 127
    frequencies = 10000 ** (-torch.arange(0, ROPE_DIM, 2, dtype=torch.float32) / ROPE_DIM)
    angles = positions[:, None] * frequencies
    slots = torch.full((capacity,), -1, dtype=torch.int64)
    slots[:active] = torch.arange(127, 127 + active)
    slots[::7] = -1
    return [
        TensorSpec("x", [capacity, D], torch.bfloat16, init_value=x),
        TensorSpec("weight", [D, HEAD_DIM], torch.bfloat16, init_value=pack_bf16_nz(weight)),
        TensorSpec("norm_weight", [HEAD_DIM], torch.bfloat16, init_value=1.0),
        TensorSpec("cosine", [capacity, ROPE_DIM // 2], torch.float32, init_value=angles.cos()),
        TensorSpec("sine", [capacity, ROPE_DIM // 2], torch.float32, init_value=angles.sin()),
        TensorSpec("slots", [capacity], torch.int64, init_value=slots),
        TensorSpec("latent", [capacity, HEAD_DIM], torch.bfloat16, init_value=0.0),
        TensorSpec("cache", [2, 128, 1, COMPRESSED_CACHE_BYTES], torch.uint8, init_value=173),
        ScalarSpec("num_tokens", torch.int32, active),
    ]


def build_c2a_state_feedback_specs(start_position):
    """Build the C2A speculative prefix and packed-cache fixtures."""
    from golden import TensorSpec

    generator = torch.Generator().manual_seed(42)
    kv = (torch.randint(0, 2, (8, HEAD_DIM), generator=generator) * 2 - 1).float()
    positions = torch.full((8,), -1, dtype=torch.int32)
    positions[:6] = torch.arange(start_position, start_position + 6)
    request_ids = torch.tensor([0] * 6 + [-1] * 2, dtype=torch.int32)
    query_starts = torch.tensor([0] + [6] * 15, dtype=torch.int32)
    state_blocks = torch.tensor([1] + [-1] * 7, dtype=torch.int32)
    state = torch.full((3, STATE_CAPACITY, STATE_WIDTH), 0.25)
    state[1].zero_()
    state[2].fill_(0.75)
    state[1, (start_position - 1) % STATE_CAPACITY, :HEAD_DIM] = 1.0
    slots = torch.full((8,), -1, dtype=torch.int64)
    pages = (3, 1, 0, 2)
    for token in range(6):
        position = start_position + token
        if position % 2:
            logical = position // 2
            page = pages[logical // C2A_STORAGE_ROWS % len(pages)]
            slots[token] = page * C2A_STORAGE_ROWS + logical % C2A_STORAGE_ROWS

    return [
        TensorSpec("kv", [8, HEAD_DIM], torch.float32, init_value=kv),
        TensorSpec("score", [8, HEAD_DIM], torch.float32, init_value=0.0),
        TensorSpec("positions", [8], torch.int32, init_value=positions),
        TensorSpec("request_ids", [8], torch.int32, init_value=request_ids),
        TensorSpec("query_starts", [16], torch.int32, init_value=query_starts),
        TensorSpec("state_blocks", [8], torch.int32, init_value=state_blocks),
        TensorSpec("slots", [8], torch.int64, init_value=slots),
        TensorSpec("norm_weight", [HEAD_DIM], torch.bfloat16, init_value=1.0),
        TensorSpec("cosine", [8, ROPE_DIM // 2], torch.float32, init_value=1.0),
        TensorSpec("sine", [8, ROPE_DIM // 2], torch.float32, init_value=0.0),
        TensorSpec("state_cache", [3, STATE_CAPACITY, STATE_WIDTH], torch.float32, init_value=state),
        TensorSpec("latent", [8, HEAD_DIM], torch.bfloat16, init_value=0.0),
        TensorSpec("cache", [4, C2A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES], torch.uint8, init_value=173),
    ]


if __name__ == "__main__":
    import argparse
    from functools import partial

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="Validate C1A and C2A compression")
    parser.add_argument("-p", "--platform", choices=("a5", "a5sim"), default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--case", choices=("c1a", "c2a", "all"), default="all")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--start-position", type=int, default=12)
    parser.add_argument("--accepted", type=int, choices=range(1, 7), default=1)
    args = parser.parse_args()
    if args.start_position < 1:
        parser.error("--start-position must be positive")
    config = {
        "backend_type": "a5",
        "device_id": args.device,
        "execution_mode": args.execution_mode or args.platform == "a5sim",
    }
    passed = True
    if args.case in ("c1a", "all"):
        print("[compressor] c1a", flush=True)
        specs = build_c1a_compressor_specs()
        valid_rows = next(int(spec.value) for spec in specs if spec.name == "num_tokens")
        result = run(
            a5_default_runtime="host_build_graph",
            fn=c1a_compressor_test,
            specs=specs,
            golden_fn=golden_c1a_compressor_test,
            compare_fn={
                "latent": ratio_allclose(atol=1e-3, rtol=1e-3, valid_rows=valid_rows, zero_tail=True),
                "cache": ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
            },
            config=config,
            compile_only=args.compile_only,
        )
        passed = result.passed
    if args.case in ("c2a", "all"):
        print("[compressor] c2a", flush=True)
        result = run(
            a5_default_runtime="host_build_graph",
            fn=c2a_compressor_test,
            specs=build_c2a_state_feedback_specs(args.start_position),
            golden_fn=partial(golden_c2a_state_feedback, start_position=args.start_position, accepted=args.accepted),
            compare_fn={
                "state_cache": ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
                "latent": ratio_allclose(atol=1e-3, rtol=1e-3, valid_rows=6, zero_tail=True),
                "cache": ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
            },
            config=config,
            compile_only=args.compile_only,
        )
        passed = result.passed and passed
    if not passed:
        raise SystemExit(1)
