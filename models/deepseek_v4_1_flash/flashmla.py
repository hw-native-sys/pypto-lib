# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Ascend 950 sparse prefill and decode with inverse RoPE and MXFP8 output."""

# Adapted from DeepSeek FlashMLA Ascend sparse attention.
# https://github.com/deepseek-ai/FlashMLA/tree/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse
# MIT License
#
# Copyright (c) 2025 DeepSeek
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import torch

import pypto.language as pl

from config import (
    CMP_BLOCKS_DYN, COMPRESSED_CACHE_BYTES, FLASH, ORI_BLOCKS_DYN, T_DYN,
    WINDOW_CACHE_BYTES,
)
from rope_tables import ROPE_ROWS_DYN
from quant import MX_GROUP

# Dynamic shape variables.
PADDED = pl.dynamic("flashmla_padded")
PREFILL_KV_ROWS = pl.dynamic("flashmla_kv_rows")

# Model config
LOCAL_H, HEAD_DIM = FLASH.num_attention_heads, FLASH.head_dim
WIDTH = LOCAL_H * HEAD_DIM
D = FLASH.hidden_size
WINDOW_KEYS, INDEX_TOPK = FLASH.sliding_window, FLASH.index_topk
SOFTMAX_SCALE = HEAD_DIM**-0.5
RESCALE_THRESHOLD = 6.0
SCALE_PAIRS = WIDTH // (2 * MX_GROUP)

# Tiling
CACHE_ROW_TILE = (WINDOW_CACHE_BYTES + 31) // 32 * 32
MERGE_ROWS = 16
HEAD_TILE = LOCAL_H // 2
KEY_TILE = 64
LANE_WIDTH = HEAD_TILE * HEAD_DIM

# V2C slots hold both lanes. C2V slots hold one lane.
QUERY_BYTES = WIDTH * 2
KV_BYTES = KEY_TILE * HEAD_DIM * 2
KV_BUFFER_BYTES = 2 * KV_BYTES
PROB_BYTES = LOCAL_H * KEY_TILE * 2
SCORE_BYTES = HEAD_TILE * KEY_TILE * 4
PV_BYTES = LANE_WIDTH * 4


@pl.jit.incore(level=pl.Level.AIC)
def _mla_cube(
    q: pl.Tensor,
    indices: pl.Tensor,
    ci: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    keys: pl.Scalar[pl.INDEX],
):
    """Keep the rotated query and each shared K/V panel in L1 through both products."""
    pl.func_attr({"split_aiv": True})
    query_buf = pl.system.reserve_buffer(name="query", size=QUERY_BYTES)
    kv_buf = pl.system.reserve_buffer(name="kv", size=KV_BUFFER_BYTES)
    prob_buf = pl.system.reserve_buffer(name="prob", size=PROB_BYTES)
    scores = pl.system.import_peer_buffer(name="scores", peer_func="_mla_vector")
    values = pl.system.import_peer_buffer(name="values", peer_func="_mla_vector")
    pl.system.aic_initialize_pipe(v2c_consumer_buf=query_buf, dir_mask=2, slot_size=QUERY_BYTES, slot_num=1, id=0)
    pl.system.aic_initialize_pipe(v2c_consumer_buf=kv_buf, dir_mask=2, slot_size=KV_BYTES, slot_num=2, id=1)
    pl.system.aic_initialize_pipe(v2c_consumer_buf=prob_buf, dir_mask=2, slot_size=PROB_BYTES, slot_num=1, id=2)
    pl.system.aic_initialize_pipe(scores, dir_mask=1, slot_size=SCORE_BYTES, slot_num=1, id=3)
    pl.system.aic_initialize_pipe(values, dir_mask=1, slot_size=PV_BYTES, slot_num=1, id=4)
    for token in pl.range(pl.tile.get_block_idx(), active, pl.tile.get_block_num()):
        query = pl.system.tpop_from_aiv(shape=[LOCAL_H, HEAD_DIM], dtype=pl.BF16, split=1, id=0)
        for k in pl.range(0, keys, KEY_TILE):
            kv = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
            qk = pl.tile.matmul(query, pl.tile.transpose_view(kv))
            pl.system.tpush_to_aiv(qk, split=1, id=3)
            prob = pl.system.tpop_from_aiv(shape=[LOCAL_H, KEY_TILE], dtype=pl.BF16, split=1, id=2)
            pv = pl.tile.matmul(prob, kv)
            pl.system.tfree_to_aiv(prob, id=2)
            pl.system.tfree_to_aiv(kv, id=1)
            pl.system.tpush_to_aiv(pv, split=1, id=4)
        pl.system.tfree_to_aiv(query, id=0)


@pl.jit.inline(auto_scope=False)
def _rotate_tail(
    data: pl.Tile[[LANE_WIDTH], dtype, pl.Mem.Vec],  # noqa: F821
    dtype: pl.constexpr,
    cosine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
    inverse: pl.constexpr,
):
    """Rotate adjacent pairs in the last 64 columns of each head."""
    with pl.reg_scope():
        half = pl.reg.active_mask(32, lanes=64)
        idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        c = pl.reg.gather(cosine, idx, half)
        s = pl.reg.gather(sine, idx, half)
        for head in pl.hardware_loop(HEAD_TILE):
            offset = head * HEAD_DIM + HEAD_DIM - 64
            src = pl.reg.load(data, offset, lanes=64)
            if inverse:
                value = src
            else:
                value = pl.reg.convert(src, dtype=pl.FP32)
            even, odd = pl.reg.dintlv(value, value)
            if inverse:
                real = pl.reg.add(pl.reg.mul(even, c, half), pl.reg.mul(odd, s, half), half)
                imag = pl.reg.sub(pl.reg.mul(odd, c, half), pl.reg.mul(even, s, half), half)
            else:
                real = pl.reg.sub(pl.reg.mul(even, c, half), pl.reg.mul(odd, s, half), half)
                imag = pl.reg.add(pl.reg.mul(odd, c, half), pl.reg.mul(even, s, half), half)
            rotated, _unused = pl.reg.intlv(real, imag)
            if inverse:
                out = rotated
            else:
                out = pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False)
            _write = pl.reg.store(data, offset, out)
    return data


@pl.jit.inline(auto_scope=False)
def _unpack_cache_rows(
    raw: pl.Tile[[rows, CACHE_ROW_TILE], pl.UINT8, pl.Mem.Vec],  # noqa: F821
    rows: pl.constexpr,
    fp4: pl.constexpr,
    attention: pl.constexpr,
):
    """Decode aligned E2M1/E4M3 or E4M3/UE8M0 cache rows into BF16."""
    flat = pl.tile.reshape(raw, [rows * CACHE_ROW_TILE])
    fp8 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(flat, pl.INT8), pl.FP8E4M3FN)
    if attention:
        out: pl.Tile[
            [rows, HEAD_DIM], pl.BF16, pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512, compact=pl.CompactMode.row_plus_one),
        ] = pl.tile.create([rows, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    else:
        out = pl.tile.create([rows * HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    if fp4:
        packed = pl.tile.reinterpret_view(raw, pl.FP4E2M1X2)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=128)
        lanes = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        if fp4:
            groups = pl.reg.shift_rights(lanes, 4, mask)
            for row in pl.hardware_loop(rows):
                base = row * CACHE_ROW_TILE
                sf = pl.reg.load(fp8, base + 256, lanes=128)
                sf32 = pl.reg.convert(sf, dtype=pl.FP32)
                sf16 = pl.reg.convert(sf32, dtype=pl.BF16, rounding="R", saturate=False)
                codes = pl.reg.interpret_cast(sf16, dtype=pl.UINT16)
                for frag in pl.unroll(4):
                    values = pl.reg.load(packed, base + frag * 64, lanes=64)
                    v = pl.reg.convert(values, dtype=pl.BF16)
                    g = pl.reg.adds(groups, pl.cast(frag * 8, pl.UINT16), mask)
                    scales = pl.reg.interpret_cast(pl.reg.gather_lanes(codes, g), dtype=pl.BF16)
                    scaled = pl.reg.mul(v, scales, mask)
                    if attention:
                        offset = row * 16 + frag * 128 * (rows + 1)
                        _stored = pl.reg.store(out, offset, scaled, mask, block_stride=rows + 1)
                    else:
                        _stored = pl.reg.store(out, row * HEAD_DIM + frag * 128, scaled, mask)
        else:
            groups = pl.reg.shift_rights(lanes, 5, mask)
            for row in pl.hardware_loop(rows):
                base = row * CACHE_ROW_TILE
                # The 16 UE8M0 codes occupy lanes 96..111 of the last aligned load.
                raw_sf = pl.reg.load(flat, base + 416, lanes=128)
                exponents = pl.reg.convert(raw_sf, dtype=pl.UINT16)
                if attention:
                    exponents = pl.reg.minimums(exponents, 224, mask)
                codes = pl.reg.shift_lefts(exponents, 7, mask)
                for frag in pl.unroll(4):
                    values = pl.reg.load(fp8, base + frag * 128, lanes=128)
                    v32 = pl.reg.convert(values, dtype=pl.FP32)
                    v = pl.reg.convert(v32, dtype=pl.BF16, rounding="R", saturate=False)
                    g = pl.reg.adds(groups, pl.cast(96 + frag * 4, pl.UINT16), mask)
                    scales = pl.reg.interpret_cast(pl.reg.gather_lanes(codes, g), dtype=pl.BF16)
                    scaled = pl.reg.mul(v, scales, mask)
                    if attention:
                        offset = row * 16 + frag * 128 * (rows + 1)
                        _stored = pl.reg.store(out, offset, scaled, mask, block_stride=rows + 1)
                    else:
                        _stored = pl.reg.store(out, row * HEAD_DIM + frag * 128, scaled, mask)
    if attention:
        result = out
    else:
        result = pl.tile.reshape(out, [rows, HEAD_DIM])
    return result


@pl.jit.inline(auto_scope=False)
def _pack_nz(src: pl.Tile[[LANE_WIDTH], pl.BF16, pl.Mem.Vec]):
    """Interleave 16-element blocks from 32 rows with a one-row NZ pad."""
    nz: pl.Tile[
        [HEAD_TILE, HEAD_DIM], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ] = pl.tile.create([HEAD_TILE, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        for row in pl.hardware_loop(HEAD_TILE):
            for frag in pl.hardware_loop(HEAD_DIM // 128):
                data = pl.reg.load(src, row * HEAD_DIM + frag * 128, lanes=128)
                offset = row * 16 + frag * 128 * (HEAD_TILE + 1)
                _stored = pl.reg.store(nz, offset, data, block_stride=HEAD_TILE + 1)
    return nz


@pl.jit.inline(auto_scope=False)
def _gather_panel(
    cache: pl.Tensor,
    indices: pl.Tensor,
    ids: pl.Tile[[KEY_TILE], pl.INT32, pl.Mem.Vec],
    token: pl.Scalar[pl.INDEX],
    start: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
    packed: pl.constexpr,
    fp4: pl.constexpr,
):
    """Gather one lane's physical KV rows and retain the mask for all 64 keys."""
    slots = pl.load(indices, [token, start], [1, KEY_TILE], target_memory=pl.Mem.Vec)
    loaded = pl.tile.reshape(slots, [KEY_TILE])
    limit = pl.cast(pl.tensor.dim(cache, 0), pl.UINT32)
    if packed:
        raw = pl.tile.create([KEY_TILE // 2, CACHE_ROW_TILE], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
        words = pl.tile.reinterpret_view(raw, pl.UINT16, shape=[KEY_TILE // 2 * CACHE_ROW_TILE // 2])
        size = KEY_TILE // 2 * CACHE_ROW_TILE // 2
    else:
        raw = pl.tile.create([KEY_TILE // 2, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        words = pl.tile.reinterpret_view(raw, pl.UINT16, shape=[KEY_TILE // 2 * HEAD_DIM])
        size = KEY_TILE // 2 * HEAD_DIM
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=KEY_TILE)
        physical = pl.reg.load(loaded, 0, lanes=KEY_TILE)
        unsigned = pl.reg.interpret_cast(physical, dtype=pl.UINT32)
        live = pl.reg.compares(unsigned, limit, full, predicate="lt")
        missing = pl.reg.broadcast(-1, lanes=KEY_TILE, dtype=pl.INT32)
        _ids = pl.reg.store(ids, 0, pl.reg.select(live, physical, missing))
        zero = pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16)
        for chunk in pl.hardware_loop(size // 128):
            _clear = pl.reg.store(words, chunk * 128, zero)

    for row in pl.range(KEY_TILE // 2):
        slot = pl.tile.read(ids, [lane * (KEY_TILE // 2) + row])
        if slot >= 0:
            src = pl.cast(slot, pl.INDEX)
            if packed:
                if fp4:
                    width = COMPRESSED_CACHE_BYTES
                else:
                    width = WINDOW_CACHE_BYTES
                raw = pl.tile.gather_row(raw, cache, [row, 0], [src, 0], [1, CACHE_ROW_TILE], valid_shape=[1, width])
            else:
                raw = pl.tile.gather_row(raw, cache, [row, 0], [src, 0], [1, HEAD_DIM])
    if packed:
        panel = _unpack_cache_rows(raw, KEY_TILE // 2, fp4, True)
    else:
        panel = _pack_nz(pl.tile.reshape(raw, [LANE_WIDTH]))
    pl.system.tpush_to_aic(panel, split=1, id=1)


@pl.jit.inline(auto_scope=False)
def _online_softmax(
    scores: pl.Tile[[HEAD_TILE, KEY_TILE], pl.FP32, pl.Mem.Vec],
    ids: pl.Tile[[KEY_TILE], pl.INT32, pl.Mem.Vec],
    state: pl.Tile[[4 * HEAD_TILE], pl.FP32, pl.Mem.Vec],
):
    """Track the running maximum, PV reference, denominator and PV correction per head."""
    probabilities: pl.Tile[
        [HEAD_TILE, KEY_TILE], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ] = pl.tile.create([HEAD_TILE, KEY_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    dots = pl.tile.reshape(scores, [HEAD_TILE * KEY_TILE])
    with pl.reg_scope():
        cols = pl.reg.full_mask(lanes=KEY_TILE)
        heads = pl.reg.full_mask(lanes=HEAD_TILE)
        floor = pl.reg.broadcast(-1e30, lanes=KEY_TILE, dtype=pl.FP32)
        live = pl.reg.compares(pl.reg.load(ids, 0, lanes=KEY_TILE), 0, cols, predicate="ge")
        prev_max = pl.reg.load(state, 0, lanes=HEAD_TILE)
        prev_ref = pl.reg.load(state, HEAD_TILE, lanes=HEAD_TILE)
        prev_sum = pl.reg.load(state, 2 * HEAD_TILE, lanes=HEAD_TILE)
        for head in pl.hardware_loop(HEAD_TILE):
            qk = pl.reg.load(dots, head * KEY_TILE, lanes=KEY_TILE)
            logits = pl.reg.muls(qk, SOFTMAX_SCALE, cols)
            peak = pl.reg.reduce_max(pl.reg.select(live, logits, floor), cols)
            _peak = pl.reg.store(state, head, peak)

        peaks = pl.reg.load(state, 0, lanes=HEAD_TILE)
        running = pl.reg.maximum(peaks, prev_max, heads)
        delta = pl.reg.reduce_max(pl.reg.sub(running, prev_ref, heads), heads)
        increase = pl.reg.broadcast(delta, lanes=HEAD_TILE, dtype=pl.FP32)
        rescale = pl.reg.compares(increase, RESCALE_THRESHOLD, heads, predicate="gt")
        reference = pl.reg.select(rescale, running, prev_ref)
        alpha = pl.reg.expdif(prev_ref, reference, heads)
        _maximum = pl.reg.store(state, 0, running)
        _scale = pl.reg.store(state, HEAD_TILE, reference)
        _alpha = pl.reg.store(state, 3 * HEAD_TILE, alpha)

        for row in pl.hardware_loop(HEAD_TILE):
            qk = pl.reg.load(dots, row * KEY_TILE, lanes=KEY_TILE)
            logits = pl.reg.muls(qk, SOFTMAX_SCALE, cols)
            ref = pl.reg.load(state, HEAD_TILE + row, lanes=1)
            center = pl.reg.broadcast(ref, lanes=KEY_TILE, dtype=pl.FP32)
            weights = pl.reg.expdif(logits, center, live)
            tile_sum = pl.reg.reduce_sum(weights, cols, reassoc=True)
            _sum = pl.reg.store(state, 2 * HEAD_TILE + row, tile_sum)
            bf = pl.reg.convert(weights, dtype=pl.BF16, rounding="R", saturate=False)
            _prob = pl.reg.store(probabilities, row * 16, bf, block_stride=HEAD_TILE + 1)
        partial = pl.reg.load(state, 2 * HEAD_TILE, lanes=HEAD_TILE)
        total = pl.reg.add(pl.reg.mul(prev_sum, alpha, heads), partial, heads)
        _total = pl.reg.store(state, 2 * HEAD_TILE, total)
    return probabilities


@pl.jit.inline(auto_scope=False)
def _accumulate_pv(
    acc: pl.Tile[[LANE_WIDTH], pl.FP32, pl.Mem.Vec],
    state: pl.Tile[[4 * HEAD_TILE], pl.FP32, pl.Mem.Vec],
):
    pv = pl.system.tpop_from_aic(shape=[HEAD_TILE, HEAD_DIM], dtype=pl.FP32, split=1, id=4)
    partial = pl.tile.reshape(pv, [LANE_WIDTH])
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        for head in pl.hardware_loop(HEAD_TILE):
            alpha = pl.reg.load(state, 3 * HEAD_TILE + head, lanes=1)
            factor = pl.reg.broadcast(alpha, lanes=64, dtype=pl.FP32)
            for col in pl.hardware_loop(HEAD_DIM // 64):
                offset = head * HEAD_DIM + col * 64
                prior = pl.reg.load(acc, offset, lanes=64)
                current = pl.reg.load(partial, offset, lanes=64)
                update = pl.reg.add(pl.reg.mul(prior, factor, mask), current, mask)
                _acc = pl.reg.store(acc, offset, update)
    pl.system.tfree_to_aic(pv, id=4)


@pl.jit.inline(auto_scope=False)
def _finish_mla(
    acc: pl.Tile[[LANE_WIDTH], pl.FP32, pl.Mem.Vec],
    state: pl.Tile[[4 * HEAD_TILE], pl.FP32, pl.Mem.Vec],
    sinks: pl.Tile[[HEAD_TILE], pl.FP32, pl.Mem.Vec],
    cosine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
):
    """Combine the sink once and quantize the inverse-rotated FP32 result."""
    with pl.reg_scope():
        heads = pl.reg.full_mask(lanes=HEAD_TILE)
        ref = pl.reg.load(state, HEAD_TILE, lanes=HEAD_TILE)
        denom = pl.reg.load(state, 2 * HEAD_TILE, lanes=HEAD_TILE)
        sink = pl.reg.load(sinks, 0, lanes=HEAD_TILE)
        peak = pl.reg.maximum(ref, sink, heads)
        corr = pl.reg.expdif(ref, peak, heads)
        mass = pl.reg.expdif(sink, peak, heads)
        total = pl.reg.add(pl.reg.mul(denom, corr, heads), mass, heads)
        _normalizer = pl.reg.store(state, 0, pl.reg.div(corr, pl.reg.maximums(total, 1.0, heads), heads))

    rotated = _rotate_tail(acc, pl.FP32, cosine, sine, True)
    payload = pl.tile.create([LANE_WIDTH], dtype=pl.INT8, target_memory=pl.Mem.Vec)
    exponents = pl.tile.create([LANE_WIDTH // MX_GROUP], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    codes = pl.tile.create([LANE_WIDTH // MX_GROUP], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        pair = pl.reg.full_mask(lanes=2)
        for row in pl.hardware_loop(HEAD_TILE):
            factor = pl.reg.load(state, row, lanes=1)
            norm = pl.reg.broadcast(factor, lanes=64, dtype=pl.FP32)
            for col in pl.hardware_loop(HEAD_DIM // 64):
                offset = row * HEAD_DIM + col * 64
                value = pl.reg.mul(pl.reg.load(rotated, offset, lanes=64), norm, mask)
                amax = pl.reg.reduce_max(pl.reg.abs(value, mask), mask, group_size=MX_GROUP)
                ratio = pl.reg.muls(pl.reg.maximums(amax, 1e-4, pair), 1.0 / 448.0, pair)
                # Round up by the FP32 mantissa mask before extracting the biased exponent.
                bits = pl.reg.interpret_cast(ratio, dtype=pl.INT32)
                exponent = pl.reg.shift_rights(pl.reg.adds(bits, 8388607, pair), 23, pair)
                _scale = pl.reg.store(exponents, offset // MX_GROUP, exponent)
                power = pl.reg.interpret_cast(pl.reg.shift_lefts(exponent, 23, pair), dtype=pl.FP32)
                quant = pl.reg.div(value, pl.reg.group_broadcast(power, lanes=64), mask)
                fp8 = pl.reg.convert(quant, dtype=pl.FP8E4M3FN, rounding="R", saturate=True)
                _payload = pl.reg.store(payload, offset, pl.reg.interpret_cast(fp8, dtype=pl.INT8))
        for i in pl.hardware_loop(LANE_WIDTH // MX_GROUP // 64):
            words = pl.reg.load(exponents, i * 64, lanes=64)
            _codes = pl.reg.store(codes, i * 64, pl.reg.convert(words, dtype=pl.UINT8, saturate=False))
    data = pl.tile.reinterpret_view(payload, pl.FP8E4M3FN, shape=[1, LANE_WIDTH])
    pairs = pl.tile.reinterpret_view(codes, pl.INT16, shape=[1, SCALE_PAIRS // 2])
    return data, pairs


@pl.jit.incore(level=pl.Level.AIV)
def _mla_vector(
    q: pl.Tensor,
    sink: pl.Tensor,
    kv: pl.Tensor,
    indices: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    rope_positions: pl.Tensor,
    extra: pl.Tensor,
    ci: pl.Tensor,
    payload: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    keys: pl.Scalar[pl.INDEX],
    packed: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    query_buf = pl.system.import_peer_buffer(name="query", peer_func="_mla_cube")
    kv_buf = pl.system.import_peer_buffer(name="kv", peer_func="_mla_cube")
    prob_buf = pl.system.import_peer_buffer(name="prob", peer_func="_mla_cube")
    scores = pl.system.reserve_buffer(name="scores", size=SCORE_BYTES)
    values = pl.system.reserve_buffer(name="values", size=PV_BYTES)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=query_buf, dir_mask=2, slot_size=QUERY_BYTES, slot_num=1, id=0)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=kv_buf, dir_mask=2, slot_size=KV_BYTES, slot_num=2, id=1)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=prob_buf, dir_mask=2, slot_size=PROB_BYTES, slot_num=1, id=2)
    pl.system.aiv_initialize_pipe(scores, dir_mask=1, slot_size=SCORE_BYTES, slot_num=1, id=3)
    pl.system.aiv_initialize_pipe(values, dir_mask=1, slot_size=PV_BYTES, slot_num=1, id=4)
    worker = pl.tile.get_block_idx()
    stride = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    sinks = pl.load(sink, [lane * HEAD_TILE], [HEAD_TILE], target_memory=pl.Mem.Vec)
    for token in pl.range(worker, active, stride):
        position = pl.tensor.read(rope_positions, [token], cache=pl.CachePolicy.DCACHE_BYPASS)
        row = pl.cast(pl.max(position, 0), pl.INDEX)
        if packed:
            angles = pl.load(cos, [row, 0], [1, 64], target_memory=pl.Mem.Vec)
            c = pl.tile.slice(angles, [1, 32], [0, 0])
            s = pl.tile.slice(angles, [1, 32], [0, 32])
        else:
            c = pl.load(cos, [row, 0], [1, 32], target_memory=pl.Mem.Vec)
            s = pl.load(sin, [row, 0], [1, 32], target_memory=pl.Mem.Vec)
        cosine = pl.tile.reshape(c, [32])
        sine = pl.tile.reshape(s, [32])
        query = pl.load(q, [token, lane * LANE_WIDTH], [1, LANE_WIDTH], target_memory=pl.Mem.Vec)
        rotated_q = _rotate_tail(pl.tile.reshape(query, [LANE_WIDTH]), pl.BF16, cosine, sine, False)
        pl.system.tpush_to_aic(_pack_nz(rotated_q), split=1, id=0)

        state = pl.tile.create([4 * HEAD_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        acc = pl.tile.create([LANE_WIDTH], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            floor = pl.reg.broadcast(-1e30, lanes=64, dtype=pl.FP32)
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            _max = pl.reg.store(state, 0, floor)
            _denom = pl.reg.store(state, 2 * HEAD_TILE, zero)
            for chunk in pl.hardware_loop(LANE_WIDTH // 64):
                _init = pl.reg.store(acc, chunk * 64, zero)

        ids = pl.tile.create([KEY_TILE], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        window_keys = pl.tensor.dim(indices, 1)
        # Publish KV[k] while the cube computes PV[k-1]. Consume the previous
        # correction before softmax replaces it, then drain the last PV.
        for k in pl.range(0, keys, KEY_TILE):
            if packed:
                if k < window_keys:
                    _gather_panel(kv, indices, ids, token, k, lane, packed, False)
                else:
                    _gather_panel(extra, ci, ids, token, k - window_keys, lane, packed, True)
            else:
                _gather_panel(kv, indices, ids, token, k, lane, packed, False)
            if k > 0:
                _accumulate_pv(acc, state)
            qk = pl.system.tpop_from_aic(shape=[HEAD_TILE, KEY_TILE], dtype=pl.FP32, split=1, id=3)
            prob = _online_softmax(qk, ids, state)
            pl.system.tfree_to_aic(qk, id=3)
            pl.system.tpush_to_aic(prob, split=1, id=2)
        _accumulate_pv(acc, state)

        data, pairs = _finish_mla(acc, state, sinks, cosine, sine)
        pl.store(data, [token, lane * LANE_WIDTH], payload)
        pl.store(pairs, [token, lane * (SCALE_PAIRS // 2)], scratch)

    # The payload and O-A scale backing have independent row capacities.
    for pad in pl.range(active + worker, pl.tensor.dim(scratch, 0), stride):
        padding = pl.tile.create([LANE_WIDTH], dtype=pl.INT8, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            zeros = pl.reg.broadcast(0, lanes=256, dtype=pl.INT8)
            for part in pl.hardware_loop(LANE_WIDTH // 256):
                _clear = pl.reg.store(padding, part * 256, zeros)
        if pad < pl.tensor.dim(payload, 0):
            blank = pl.tile.reinterpret_view(padding, pl.FP8E4M3FN, shape=[1, LANE_WIDTH])
            pl.store(blank, [pad, lane * LANE_WIDTH], payload)
        pair_pad = pl.tile.reinterpret_view(padding, pl.INT16, shape=[1, LANE_WIDTH // 2])
        pl.store(pl.tile.slice(pair_pad, [1, SCALE_PAIRS // 2], [0, 0]), [pad, lane * (SCALE_PAIRS // 2)], scratch)
    return payload, scratch


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _mla_group(
    q: pl.Tensor,
    sink: pl.Tensor,
    kv: pl.Tensor,
    indices: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    rope_positions: pl.Tensor,
    extra: pl.Tensor,
    ci: pl.Tensor,
    payload: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    keys: pl.Scalar[pl.INDEX],
    packed: pl.constexpr,
):
    # The query and index shapes identify the matching vector peer in multi-layer graphs.
    _mla_cube(q, indices, ci, active, keys)
    payload, scratch = _mla_vector(q, sink, kv, indices, cos, sin, rope_positions, extra, ci, payload, scratch, active, keys, packed)
    return payload, scratch


@pl.jit.inline(auto_scope=False)
def _flash_mla(
    q: pl.Tensor, sink: pl.Tensor, kv: pl.Tensor, indices: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, rope_positions: pl.Tensor, extra: pl.Tensor, ci: pl.Tensor,
    payload: pl.Tensor, scales: pl.Tensor, active: pl.Scalar[pl.INT32],
    extra_keys: pl.Scalar[pl.INT32], packed: pl.constexpr,
):
    keys = pl.tensor.dim(indices, 1) + extra_keys
    if packed:
        rows = pl.tensor.dim(kv, 0) * pl.tensor.dim(kv, 1)
        cache = pl.reshape(kv, [rows, pl.tensor.dim(kv, 3)])
        extra_rows = pl.tensor.dim(extra, 0) * pl.tensor.dim(extra, 1)
        compressed = pl.reshape(extra, [extra_rows, pl.tensor.dim(extra, 3)])
    else:
        cache = kv
        compressed = kv
    workers = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    workers = pl.max(1, pl.min(workers, active))
    pitch = pl.tensor.dim(scales, 1)
    scratch = pl.create_tensor([pitch, SCALE_PAIRS], dtype=pl.INT16)
    with pl.spmd(workers, name_hint="flash_mla"):
        quantized, row_pairs = _mla_group(
            q, sink, cache, indices, cos, sin, rope_positions, compressed, ci, payload, scratch, active, keys, packed,
        )

    # Transpose 16-token panels from [token, head, pair] to [head, pair, token].
    panels = pitch // 16 * (SCALE_PAIRS // 64)
    lanes = pl.min(panels, pl.system.available_aiv_count())
    for worker in pl.spmd(lanes, name_hint="flash_mla_scales"):
        for panel in pl.range(worker, panels, lanes):
            row = panel // (SCALE_PAIRS // 64) * 16
            col = panel % (SCALE_PAIRS // 64) * 64
            src = pl.load(row_pairs, [row, col], [16, 64], target_memory=pl.Mem.Vec)
            src_flat = pl.tile.reshape(src, [1024])
            dest = pl.tile.create([1024], dtype=pl.INT16, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=128)
                positions = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
                token = pl.reg.bitwise_and(positions, pl.reg.broadcast(15, lanes=128, dtype=pl.UINT16), mask)
                token_base = pl.reg.shift_lefts(token, 6, mask)
                offsets = pl.reg.add(token_base, pl.reg.shift_rights(positions, 4, mask), mask)
                for group in pl.hardware_loop(8):
                    pairs = pl.reg.gather(src_flat, offsets, mask, base_offset=group * 8)
                    _write = pl.reg.store(dest, group * 128, pairs)
            pl.store(pl.tile.reshape(dest, [64, 16]), [col, row], scales)
    return quantized, scales


@pl.jit.inline(auto_scope=False)
def decode_mla(
    q: pl.Tensor, wi: pl.Tensor, window: pl.Tensor, ci: pl.Tensor, extra: pl.Tensor, sink: pl.Tensor,
    angles: pl.Tensor, positions: pl.Tensor, active: pl.Scalar[pl.INT32], extra_keys: pl.constexpr,
):
    """Run decode FlashMLA and return its MXFP8 activations and scale backing."""
    # The window index view covers the planned queries. Q can include padding.
    rows = pl.tensor.dim(wi, 0)
    payload = pl.create_tensor([rows, WIDTH], dtype=pl.FP8E4M3FN)
    scale_rows = pl.max(16, (rows + 15) // 16 * 16)
    scales = pl.create_tensor([WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
    return _flash_mla(
        q, sink, window, wi, angles, angles, positions, extra, ci, payload, scales, active, extra_keys, True,
    )


@pl.jit.inline(auto_scope=False)
def prefill_mla(
    q: pl.Tensor, indices: pl.Tensor, kv: pl.Tensor, sink: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, positions: pl.Tensor,
    payload: pl.Tensor, scales: pl.Tensor, active: pl.Scalar[pl.INT32],
):
    """Read the resident RoPE tables using the absolute position of each query."""
    return _flash_mla(q, sink, kv, indices, cos, sin, positions, kv, indices, payload, scales, active, 0, False)


@pl.jit.inline(auto_scope=False)
def merge_prefill_indices(merged: pl.Tensor, window: pl.Tensor, selected: pl.Tensor,
                          main_offset: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INT32]):
    """Join workspace SWA indices with the selected gathered compressed positions.

    The native DeepInfer TopK already returns positions in the gathered compressed KV (``ks + idx``) with -1
    for missing entries, so the main part is ``selected + main_offset`` without any physical remap.
    """
    blocks = (active + MERGE_ROWS - 1) // MERGE_ROWS
    workers = pl.max(1, pl.min(blocks, 2 * pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="prefill_merge_indices"):
        worker = pl.tile.get_block_idx()
        offset = pl.cast(main_offset, pl.INT32)
        for block in pl.range(worker, blocks, workers):
            row = block * MERGE_ROWS
            count = pl.min(MERGE_ROWS, active - row)
            swa = pl.load(window, [row, 0], [MERGE_ROWS, 128], valid_shape=[count, 128], target_memory=pl.Mem.Vec)
            pl.store(swa, [row, 0], merged)
            src = pl.load(selected, [row, 0], [MERGE_ROWS, 512], valid_shape=[count, 512], target_memory=pl.Mem.Vec)
            slots = pl.tile.reshape(pl.set_validshape(src, MERGE_ROWS, 512), [MERGE_ROWS * 512])
            out = pl.tile.create([MERGE_ROWS * 512], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=64)
                missing = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                for step in pl.hardware_loop(count * 8):
                    slot = pl.reg.load(slots, step * 64, lanes=64)
                    live = pl.reg.compares(slot, 0, full, predicate="ge")
                    absolute = pl.reg.adds(slot, offset, full)
                    _write = pl.reg.store(out, step * 64, pl.reg.select(live, absolute, missing))
            panel = pl.set_validshape(pl.tile.reshape(out, [MERGE_ROWS, 512]), count, 512)
            pl.store(panel, [row, 128], merged)
    return merged


@pl.jit(auto_scope=False)
def l2_decode_mla(
    q: pl.Tensor[[T_DYN, 32768], pl.BF16],
    wi: pl.Tensor[[T_DYN, 128], pl.INT32],
    window: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    ci: pl.Tensor[[T_DYN, 512], pl.INT32],
    extra: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    sink: pl.Tensor[[64], pl.FP32],
    angles: pl.Tensor[[ROPE_ROWS_DYN, 64], pl.FP32],
    positions: pl.Tensor[[T_DYN], pl.INT32],
    payload: pl.Out[pl.Tensor[[PADDED, 32768], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[512, PADDED], pl.INT16]],
    active: pl.Scalar[pl.INT32], start: pl.Scalar[pl.INT32], compressed_keys: pl.Scalar[pl.INT32],
):
    # Slice the physical inputs to exercise nonzero offsets and poisoned padding.
    pl.system.set_outer_calendar_hash(pl.cast(active, pl.INT64) * (INDEX_TOPK + 1) + compressed_keys)
    end = start + pl.max(1, active)
    query = q[start:end, :]
    window_indices = wi[start:end, :]
    compressed_indices = ci[start:end, :]
    query_positions = positions[start:end]
    extra_keys = INDEX_TOPK
    if compressed_keys == 0:
        extra_keys = 0
    return _flash_mla(
        query, sink, window, window_indices, angles, angles, query_positions, extra, compressed_indices,
        payload, scales, active, extra_keys, True,
    )


@pl.jit(auto_scope=False)
def l2_prefill_mla(
    q: pl.Tensor[[T_DYN, 32768], pl.BF16],
    indices: pl.Tensor[[T_DYN, 640], pl.INT32],
    kv: pl.Tensor[[PREFILL_KV_ROWS, 512], pl.BF16],
    sink: pl.Tensor[[64], pl.FP32],
    cos: pl.Tensor[[ROPE_ROWS_DYN, 32], pl.FP32],
    sin: pl.Tensor[[ROPE_ROWS_DYN, 32], pl.FP32],
    positions: pl.Tensor[[T_DYN], pl.INT32],
    payload: pl.Out[pl.Tensor[[PADDED, 32768], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[512, PADDED], pl.INT16]],
):
    rows = pl.tensor.dim(q, 0)
    cos.bind_dynamic(0, ROPE_ROWS_DYN)
    sin.bind_dynamic(0, ROPE_ROWS_DYN)
    pl.system.set_outer_calendar_hash(rows)
    return prefill_mla(q, indices, kv, sink, cos, sin, positions, payload, scales, rows)


def _rope_inputs(rows, prefill):
    from quant import pack_quantized_cache, quantize_mxfp4_cache, quantize_mxfp8_cache

    # Two opposite keys: after Q RoPE, neighboring heads strongly prefer different pages.
    # Without Q RoPE the queries are orthogonal to both keys. Row zero is completely masked.
    h, d = LOCAL_H, HEAD_DIM
    row = torch.arange(rows)[:, None]
    sign = (1 - 2 * (torch.arange(h) % 2)).float()
    angle_sign = (1 - 2 * ((row + torch.arange(32)) % 2)).float()
    q = torch.zeros(rows, h, d, dtype=torch.bfloat16)
    q[:, :, -63::2] = -256 * sign[None, :, None] * angle_sign[:, None, :]
    key = (2.0 ** ((torch.arange(d) // 32) % 7 - 3)).bfloat16()
    # Cover the scale floor, an exact 448 boundary and a value above it.
    key[64:96], key[96:128], key[128:160] = 0, 1.875, 1.75
    key[-64::2], key[-63::2] = 1, 0
    # A 45-degree inverse rotation raises this pair's maximum past 1.75.
    key[-2:] = 1.5
    cos = torch.zeros(rows, 32)
    cos[:, -1] = 2 ** -0.5
    angle_sign[:, -1] *= 2 ** -0.5
    window = key.repeat(1, 128, 1, 1)
    extra = -2 * window
    wi = torch.full((rows, 128), -1, dtype=torch.int32)
    ci = torch.full((rows, 512), -1, dtype=torch.int32)
    wi[1::2, 0], ci[1::2, 0] = 17, 29
    # A masked pair must leave the following live pair in its original slot.
    wi[2::2, 2], ci[2::2, 3] = 17, 29
    values = dict(q=q.flatten(1))
    if prefill:
        values["indices"] = torch.cat((wi, torch.where(ci >= 0, ci + 128, -1)), dim=1)
        values["kv"] = torch.cat((window, extra), dim=1).reshape(-1, d)
    else:
        wp, ws = quantize_mxfp8_cache(window)
        ep, es = quantize_mxfp4_cache(extra, 16, "e4m3")
        values.update(wi=wi, window=pack_quantized_cache(wp, ws), ci=ci, extra=pack_quantized_cache(ep, es))
    values.update(sink=torch.full((h,), -100.0), cos=cos, sin=angle_sign)
    return values


def _rescale_inputs(rows):
    """Cross the group rescale threshold on one lane, with holes and a live final key."""
    generator = torch.Generator().manual_seed(410)
    query = torch.zeros(rows, LOCAL_H, HEAD_DIM, dtype=torch.bfloat16)
    query[:, :, 0] = 16
    query[:, 0, 0] = 32
    kv = torch.randn(4, HEAD_DIM, generator=generator).bfloat16()
    kv[:, 0] = torch.tensor([0, 4, 5, 7])
    indices = torch.full((rows, WINDOW_KEYS + INDEX_TOPK), -1, dtype=torch.int32)
    indices[:, :2] = torch.tensor([len(kv), torch.iinfo(torch.int32).max])
    indices[1:, [2, 3, 95, 160, -1]] = torch.tensor([0, 0, 1, 2, 3], dtype=torch.int32)
    indices[2:, :128] = -1
    return dict(
        q=query.flatten(1), indices=indices, kv=kv,
        sink=torch.linspace(-1, 5, LOCAL_H), cos=torch.ones(rows, 32), sin=torch.zeros(rows, 32),
    )


def _packed_inputs(rows, active, start, compressed_keys, case):
    from quant import pack_quantized_cache, quantize_mxfp4_cache, quantize_mxfp8_cache

    window_pages = 1 if case == "codes" else 2
    compressed_pages = 1 if not compressed_keys or case in ("codes", "empty-compressed") else 4
    generator = torch.Generator().manual_seed(4102026 + active)
    query = torch.randn(rows, LOCAL_H * HEAD_DIM, generator=generator).mul_(0.35).bfloat16()
    window = torch.randn(window_pages, 128, 1, HEAD_DIM, generator=generator).mul_(0.6).bfloat16()
    wp, ws = quantize_mxfp8_cache(window)
    wi = torch.full((rows, WINDOW_KEYS), -1, dtype=torch.int32)
    for row in range(rows):
        kind = row % 6
        if kind == 1:
            wi[row, :13] = torch.arange(13, dtype=torch.int32) + 127
        elif kind == 2:
            wi[row] = (torch.arange(WINDOW_KEYS, dtype=torch.int32) + 221) % 256
        elif kind == 3:
            wi[row] = torch.arange(WINDOW_KEYS, dtype=torch.int32) + 96
        elif kind == 4:
            wi[row] = torch.randint(0, 256, (WINDOW_KEYS,), generator=generator, dtype=torch.int32)
            wi[row, ::7] = -1
            wi[row, 5:9] = 17
        elif kind == 5:
            wi[row, :65] = torch.arange(65, dtype=torch.int32) + 64
    compressed = torch.randn(compressed_pages, 128, 1, HEAD_DIM, generator=generator).mul_(0.6).bfloat16()
    cp, cs = quantize_mxfp4_cache(compressed, 16, "e4m3")
    ci = torch.randint(0, compressed_pages * 128, (rows, INDEX_TOPK), generator=generator, dtype=torch.int32)
    ci[:, ::19] = torch.iinfo(torch.int32).min
    ci[:, 5:9] = 17
    if case == "codes":
        wp = torch.linspace(-448, 448, 128 * HEAD_DIM).reshape(1, 128, 1, HEAD_DIM)
        wp = wp.to(torch.float8_e4m3fn)
        physical_rows = torch.arange(128).reshape(128, 1)
        packed = torch.arange(128 * (HEAD_DIM // 2)).reshape(128, HEAD_DIM // 2)
        cp = ((packed * 37 + physical_rows * 13) % 256).to(torch.uint8)
        cp = cp.reshape(1, 128, 1, HEAD_DIM // 2)
        scales = torch.tensor([0.125, 0.25, 1.0, 64.0], dtype=torch.bfloat16)
        row_scale = (2.0 ** (physical_rows.remainder(5) - 2)).bfloat16()
        ws = scales.repeat(128 * (HEAD_DIM // 32) // 4).reshape(128, HEAD_DIM // 32) * row_scale
        cs = scales.repeat(128 * (HEAD_DIM // 16) // 4).reshape(128, HEAD_DIM // 16) * row_scale
        ws = ws.reshape(1, 128, 1, HEAD_DIM // 32).to(torch.float8_e8m0fnu)
        cs = cs.reshape(1, 128, 1, HEAD_DIM // 16).to(torch.float8_e4m3fn)
        wi.fill_(-2)
        ci.fill_(torch.iinfo(torch.int32).min)
        for row in range(rows):
            if compressed_keys and row % 2:
                ci[row, 0] = row % 128
            else:
                wi[row, 0] = row % 128
        query.zero_()
    elif case == "empty-compressed":
        ci.fill_(-1)
    elif case == "tile-transitions":
        # Per worker: eight sparse queries, all four compressed parts
        # live on the ninth, then holes again in the suffix.
        ci.fill_(torch.iinfo(torch.int32).min)
        current = ci[start:start + active]
        batch_end = 8 * 32
        dense_end = batch_end + 32
        current[:batch_end, 130:133] = 17
        current[batch_end:dense_end, ::128] = torch.arange(INDEX_TOPK // 128, dtype=torch.int32)
        current[dense_end:, 400:403] = 29
    else:
        ci[(wi < 0).all(dim=-1)] = -1
    if active:
        wi[start] = -1
        ci[start] = -1
    query[:start] = float("nan")
    query[start + active:] = float("nan")
    values = dict(q=query, wi=wi, window=pack_quantized_cache(wp, ws))
    values.update(ci=ci, extra=pack_quantized_cache(cp, cs))
    if not compressed_keys:
        values["ci"].fill_(-1)
        values["extra"].zero_()
    values["sink"] = torch.full((LOCAL_H,), -100.0) if case == "codes" else torch.linspace(-6.0, -1.0, LOCAL_H)
    values["cos"] = torch.ones(rows, 32)
    values["sin"] = torch.zeros(rows, 32)
    return values


def build_specs(active, *, prefill=False, case="rope", start=0, compressed_keys=INDEX_TOPK):
    from golden import ScalarSpec, TensorSpec

    if case == "rope":
        values = _rope_inputs(active, prefill)
    elif case == "rescale":
        values = _rescale_inputs(active)
    else:
        values = _packed_inputs(start + active + 1, active, start, compressed_keys, case)
    if prefill:
        # Use noncontiguous absolute positions and poison the token-indexed rows.
        positions = 4096 + 2 * torch.arange(active, dtype=torch.int32).flip(0)
        table_rows = 4096 + 2 * active
        cosine = torch.ones(table_rows, 32, dtype=torch.float32)
        sine = torch.zeros_like(cosine)
        cosine[positions.long()] = values["cos"]
        sine[positions.long()] = values["sin"]
        values.update(cos=cosine, sin=sine, positions=positions)
    else:
        rows = values["q"].shape[0]
        positions = 4096 + 2 * torch.arange(rows, dtype=torch.int32).flip(0)
        table = torch.zeros(4096 + 2 * rows, 64, dtype=torch.float32)
        table[0, :32] = 1
        table[positions.long()] = torch.cat((values.pop("cos"), values.pop("sin")), dim=1)
        values.update(angles=table, positions=positions)
    padded = max(16, (active + 15) // 16 * 16)
    specs = [TensorSpec(k, v.shape, v.dtype, init_value=v) for k, v in values.items()]
    specs += [TensorSpec("payload", (padded, WIDTH), torch.float8_e4m3fn),
              TensorSpec("scales", (WIDTH // (2 * MX_GROUP), padded), torch.int16)]
    if not prefill:
        specs += [ScalarSpec("active", torch.int32, active, compile_runtime=True),
                  ScalarSpec("start", torch.int32, start, compile_runtime=True),
                  ScalarSpec("compressed_keys", torch.int32, compressed_keys)]
    return specs


def golden_gather_sparse_attention(
    query: torch.Tensor,
    window_indices: torch.Tensor,
    window: torch.Tensor,
    compressed_indices: torch.Tensor,
    compressed: torch.Tensor,
    sink: torch.Tensor,
    *,
    compressed_keys: int,
    num_tokens: int | None = None,
    key_tile: int = 64,
) -> torch.Tensor:
    """Attend packed FP8/FP4 cache rows with online BF16 PV and one final sink."""
    from quant import dequantize_mxfp4_cache, dequantize_mxfp8_cache, unpack_quantized_cache

    tokens = query.shape[0] if num_tokens is None else num_tokens
    heads = sink.numel()
    head_group = min(32, heads)
    head_dim = query.shape[-1] if query.ndim == 3 else query.shape[-1] // heads
    q = query[:tokens].reshape(tokens, heads, head_dim)
    output = torch.empty_like(q, dtype=torch.float32)
    sources = [(window, window_indices, False)]
    if compressed_keys:
        sources.append((compressed, compressed_indices[:, :compressed_keys], True))
    for token_begin in range(0, tokens, 128):
        token_end = min(token_begin + 128, tokens)
        chunk = q[token_begin:token_end].float()
        maximum = chunk.new_full(chunk.shape[:-1], -1e30)
        scale_max = maximum
        denominator = torch.zeros_like(maximum)
        numerator = torch.zeros_like(chunk)
        for cache, indices, fp4 in sources:
            flat_cache = cache.reshape(-1, cache.shape[-1])
            for begin in range(0, indices.shape[-1], key_tile):
                rows = indices[token_begin:token_end, begin:begin + key_tile].long()
                valid = (rows >= 0) & (rows < flat_cache.shape[0])
                if not valid.any():
                    continue
                packed = flat_cache[rows.masked_fill(~valid, 0)]
                if packed.dtype == torch.bfloat16:
                    values = packed
                else:
                    payload, scales = unpack_quantized_cache(packed, fp4, head_dim=head_dim)
                    if fp4:
                        values = dequantize_mxfp4_cache(payload, scales, 16, "e4m3")
                    else:
                        values = dequantize_mxfp8_cache(payload, scales)
                values = values.bfloat16().float().masked_fill(~valid.unsqueeze(-1), 0)
                scores = torch.einsum("thd,tkd->thk", chunk, values) * head_dim**-0.5
                scores = scores.masked_fill(~valid.unsqueeze(1), -1e30)
                maximum = torch.maximum(maximum, scores.amax(dim=-1))
                # FlashMLA tracks the running maximum separately from the one used for PV.
                # Each AIV rescales its 32 heads together when any scaled logit rises by > 6.
                delta = (maximum - scale_max).unflatten(-1, (-1, head_group))
                rescale = (delta.amax(dim=-1, keepdim=True) > 6).expand_as(delta).flatten(-2)
                next_scale_max = torch.where(rescale, maximum, scale_max)
                correction = torch.exp(scale_max - next_scale_max)
                probabilities = torch.exp(scores - next_scale_max.unsqueeze(-1))
                probabilities = probabilities.masked_fill(~valid.unsqueeze(1), 0)
                denominator = denominator * correction + probabilities.sum(dim=-1)
                weighted = torch.einsum("thk,tkd->thd", probabilities.bfloat16().float(), values)
                numerator = numerator * correction.unsqueeze(-1) + weighted
                scale_max = next_scale_max
        final_maximum = torch.maximum(scale_max, sink.float())
        correction = torch.exp(scale_max - final_maximum)
        denominator = denominator * correction + torch.exp(sink.float() - final_maximum)
        output[token_begin:token_end] = numerator * (correction / denominator).unsqueeze(-1)
    return output.reshape(query[:tokens].shape)


def fused_checks(exact):
    # Apply attention tolerance in BF16 space, then round its
    # endpoints into the actual group's E4M3 scale. Padding and code fixtures are exact.
    reference = {}

    def golden(t):
        from qkv_proj_rope import golden_rope_tail
        from quant import quantize_mxfp8_upward_e8m0

        n = int(t.get("active", t["q"].shape[0]))
        start = int(t.get("start", 0))
        rows = slice(start, start + n)
        rope_rows = t["positions"][rows].long().clamp_min(0)
        if "angles" in t:
            cos, sin = t["angles"][rope_rows].chunk(2, dim=1)
        else:
            cos, sin = t["cos"][rope_rows], t["sin"][rope_rows]
        q = golden_rope_tail(t["q"][rows].reshape(n, LOCAL_H, HEAD_DIM), cos, sin)
        if "kv" in t:
            value = golden_gather_sparse_attention(q, t["indices"], t["kv"], t["indices"], t["kv"],
                                                   t["sink"], compressed_keys=0)
        else:
            value = golden_gather_sparse_attention(q, t["wi"][rows], t["window"], t["ci"][rows], t["extra"],
                                                   t["sink"], compressed_keys=int(t["compressed_keys"]), key_tile=64)
        value = golden_rope_tail(value, cos, sin, inverse=True)
        value = value.reshape(n, LOCAL_H * HEAD_DIM // 32, 32).float()
        reference["value"] = value
        t["payload"].view(torch.uint8).zero_()
        t["scales"].view(torch.uint8).zero_()
        if n:
            payload, codes = quantize_mxfp8_upward_e8m0(value.flatten(1))
            t["payload"][:n] = payload.reshape(n, -1)
            t["scales"][:, :n].copy_(codes.contiguous().view(torch.int16).T)

    def check(actual, expected, *, actual_outputs, **_):
        v = reference["value"]
        n = len(v)
        padding = actual[:, n:] if actual.dtype == torch.int16 else actual[n:].view(torch.uint8)
        if padding.count_nonzero():
            return False, "padded output is not zero"
        if exact or not n:
            a, b = actual.view(torch.uint8), expected.view(torch.uint8)
            eq = a == b
            if actual.dtype == torch.float8_e4m3fn:
                eq |= ((a | b) & 127) == 0
        else:
            from quant import mxfp8_upward_exponent

            def upward(amax):
                return (mxfp8_upward_exponent(amax) + 127).to(torch.uint8)

            err = 0.003 + 0.03 * v.abs()
            codes = actual_outputs["scales"][:, :n].T.contiguous().view(torch.uint8)
            if actual.dtype == torch.int16:
                lo = upward((v.abs() - err).clamp_min(0).amax(-1))
                hi = upward((v.abs() + err).amax(-1))
                eq = (codes >= lo) & (codes <= hi)
                eq &= (v.abs().amax(-1) != 0) | (codes == 105)
            else:
                inv = torch.exp2(127 - codes.float()).unsqueeze(-1)
                def rounded(x):
                    return (x * inv).clamp(-448, 448).to(torch.float8_e4m3fn).float()
                a = actual[:n].float().reshape_as(v)
                eq = (a >= rounded(v - err)) & (a <= rounded(v + err))
        return bool(eq.all()), f"{int((~eq).sum())} invalid MXFP8 output values"

    return golden, {"payload": check, "scales": check}


def _cases(phase, rows):
    if phase != "decode":
        yield True, "rope", rows or 33, 0, 0
        if rows is None:
            yield True, "rescale", 3, 0, 0
    if phase == "prefill":
        return
    yield False, "rope", rows or 33, 0, INDEX_TOPK
    if rows is not None:
        return
    for keys in (0, INDEX_TOPK):
        for n in (0, 1, 3, 33, 64, 96, 128, 129):
            yield False, "normal", n, 0, keys
        yield False, "normal", 7, 3, keys
        yield False, "normal", 72, 1, keys
        yield False, "codes", 7, 3, keys
    yield False, "codes", 72, 1, INDEX_TOPK
    yield False, "tile-transitions", 320, 1, INDEX_TOPK
    yield False, "empty-compressed", 128, 1, INDEX_TOPK


if __name__ == "__main__":
    import argparse
    from golden import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--phase", choices=["both", "decode", "prefill"], default="both")
    parser.add_argument("--rows", type=int, help="Run only the RoPE fixture with this many rows")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    if args.rows is not None and args.rows < 2:
        parser.error("at least two rows are needed for the masked and live cases")

    torch.set_num_threads(8)
    for prefill, case, n, start, keys in _cases(args.phase, args.rows):
        print(f"[FlashMLA] {prefill=} {case=} {n=} {start=} {keys=}", flush=True)
        golden, checks = fused_checks(case in ("rope", "codes") or n <= 1)
        result = run(
            l2_prefill_mla if prefill else l2_decode_mla,
            build_specs(n, prefill=prefill, case=case, start=start, compressed_keys=keys),
            golden_fn=golden, compare_fn=checks,
            config=dict(backend_type=args.platform, execution_mode=False, device_id=args.device),
            a5_default_runtime="host_build_graph", compile_only=args.compile_only,
        )
        if not result.passed:
            raise RuntimeError(result.error)
