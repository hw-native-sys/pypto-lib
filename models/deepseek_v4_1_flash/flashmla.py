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
WINDOW_KEYS, INDEX_TOPK = FLASH.sliding_window, FLASH.index_topk
SOFTMAX_SCALE = HEAD_DIM**-0.5
RESCALE_THRESHOLD = 6.0
FP32_LOWEST = -3.4028234663852886e38
SCALE_PAIRS = WIDTH // (2 * MX_GROUP)

# Tiling
CACHE_ROW_TILE = (WINDOW_CACHE_BYTES + 31) // 32 * 32
MERGE_ROWS = 16
HEAD_TILE = LOCAL_H // 2
KEY_TILE = 64
LANE_WIDTH = HEAD_TILE * HEAD_DIM
SUM_LANES = 8
MAX_TRIM_JOBS = 64
SCAN_ROWS = 32
FLAG_OFFSET = HEAD_TILE * (3 + SUM_LANES)
PREV_ALPHA = FLAG_OFFSET + HEAD_TILE
# A5 loads a full FP32 register, with only HEAD_TILE active heads.
ANGLE_BASE = PREV_ALPHA + KEY_TILE
STATE_SIZE = ANGLE_BASE + KEY_TILE
# Decode uses TPipe 0..3 for KV and P. Prefill uses TPipe 0..1 for P
# and separate events for the four KV slots. Each AIV has its own bank.
KV_EVENT = 2
PV_EVENT = 6
QK_EVENT = 8
QUERY_READY = 10
RESCALE_EVENT = 12
QUERY_FREE = 13
LANE_EVENT_OFFSET = 16
PANEL_COUNT = (WINDOW_KEYS + INDEX_TOPK) // KEY_TILE
# Shared prefill word. Two 4-bit panel counts, a 22-bit cache row and one window bit.
DIRECT_ROW_LIMIT = 1 << 22
DIRECT_WINDOW = 1 << 30
# One DMA classification and one visibility minimum per 64-key panel.
BASE_WORDS = (2 * PANEL_COUNT + 7) // 8 * 8
SUM_BASE = 3 * HEAD_TILE

# V2C slots hold both lanes. C2V slots hold one lane.
QUERY_BYTES = WIDTH * 2
KV_BYTES = KEY_TILE * HEAD_DIM * 2
# Prefill can post the next query's first panel in slot 0 while slots
# 1..3 serve the current query. Decode uses all four slots as a FIFO.
KV_SLOTS = 4
KV_BUFFER_BYTES = KV_SLOTS * KV_BYTES
PROB_BYTES = LOCAL_H * KEY_TILE * 2
QUERY_BUFFER_BYTES = 2 * QUERY_BYTES


@pl.jit.inline(auto_scope=False)
def _query_range(active: pl.Scalar[pl.INT32], packed: pl.constexpr):
    """Decode assigns contiguous runs for window reuse. Prefill stripes queries across cores."""
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    if packed:
        size = active // workers
        extra = active % workers
        first = worker * size + pl.min(worker, extra)
        last = (worker + 1) * size + pl.min(worker + 1, extra)
        step = pl.cast(1, pl.INDEX)
    else:
        first = worker
        last = pl.cast(active, pl.INDEX)
        step = workers
    return first, last, step


@pl.jit.inline(auto_scope=False)
def _scan_tail_tiles(indices: pl.Tensor, bounds: pl.Tensor, active: pl.Scalar[pl.INT32],
                     workers: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX]):
    """Find the last live panel and dense ranges that the AIC can load without an AIV gather."""
    pl.static_assert(KEY_TILE == 64 and PANEL_COUNT < 16, "The two panel counts must fit in four bits")
    pl.static_assert(WINDOW_KEYS == 2 * KEY_TILE, "The window occupies two consecutive L1 slots")
    with pl.spmd(workers, name_hint="flash_mla_live_ends"):
        worker = pl.tile.get_block_idx()
        limit = pl.cast(rows, pl.UINT32)
        # Read consecutive tokens together and write one aligned bound per token.
        for first in pl.range(worker * SCAN_ROWS, active, workers * SCAN_ROWS):
            count_rows = pl.min(SCAN_ROWS, active - first)
            end = pl.tile.create([SCAN_ROWS * 8], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            if active <= workers * MAX_TRIM_JOBS:
                raw = pl.tile.create([SCAN_ROWS, WINDOW_KEYS + INDEX_TOPK], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                raw = pl.tile.gather_row(raw, indices, [0, 0], [first, 0], [SCAN_ROWS, WINDOW_KEYS + INDEX_TOPK],
                                         valid_shape=[count_rows, pl.tensor.dim(indices, 1)])
                ids = pl.tile.reshape(raw, [SCAN_ROWS * (WINDOW_KEYS + INDEX_TOPK)])
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 6)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 6)
                with pl.reg_scope(auto_sync=False):
                    for row in pl.hardware_loop(count_rows):
                        mask = pl.reg.full_mask(lanes=KEY_TILE)
                        last = pl.reg.broadcast(WINDOW_KEYS, lanes=KEY_TILE, dtype=pl.INT32)
                        item = row * (WINDOW_KEYS + INDEX_TOPK)
                        first_id = pl.reg.load(ids, item + WINDOW_KEYS, lanes=1)
                        origin = pl.reg.broadcast(first_id, lanes=KEY_TILE, dtype=pl.INT32)
                        positions = pl.reg.index_gen(0, lanes=KEY_TILE, dtype=pl.INT32)
                        first_w = pl.reg.load(ids, item, lanes=1)
                        window_origin = pl.reg.broadcast(first_w, lanes=KEY_TILE, dtype=pl.INT32)
                        window_ok = mask
                        for t0 in pl.unroll(WINDOW_KEYS // KEY_TILE):
                            w_ids = pl.reg.load(ids, item + t0 * KEY_TILE, lanes=KEY_TILE)
                            w_live = pl.reg.compares(pl.reg.interpret_cast(w_ids, dtype=pl.UINT32), limit, mask, predicate="lt")
                            w_offsets = pl.reg.adds(positions, pl.cast(t0 * KEY_TILE, pl.INT32), mask)
                            w_base = pl.reg.sub(w_ids, w_offsets, mask)
                            w_match = pl.reg.compare(w_base, window_origin, w_live, predicate="eq")
                            window_ok = pl.reg.mask_and(window_ok, w_match)
                        on = pl.reg.broadcast(DIRECT_WINDOW, lanes=KEY_TILE, dtype=pl.INT32)
                        off = pl.reg.broadcast(0, lanes=KEY_TILE, dtype=pl.INT32)
                        direct_window = pl.reg.reduce_min(pl.reg.select(window_ok, on, off), mask)
                        # Once any lane breaks the consecutive run, later panels stay on the gather path.
                        prefix = last
                        contiguous = mask
                        for t in pl.unroll(INDEX_TOPK // KEY_TILE):
                            slots = pl.reg.load(ids, item + WINDOW_KEYS + t * KEY_TILE, lanes=KEY_TILE)
                            idx = pl.reg.interpret_cast(slots, dtype=pl.UINT32)
                            live = pl.reg.compares(idx, limit, mask, predicate="lt")
                            bound = pl.cast(WINDOW_KEYS + (t + 1) * KEY_TILE, pl.INT32)
                            value = pl.reg.broadcast(bound, lanes=KEY_TILE, dtype=pl.INT32)
                            last = pl.reg.select(live, value, last)
                            offsets = pl.reg.adds(positions, pl.cast(t * KEY_TILE, pl.INT32), mask)
                            bases = pl.reg.sub(slots, offsets, mask)
                            match = pl.reg.compare(bases, origin, live, predicate="eq")
                            contiguous = pl.reg.mask_and(contiguous, match)
                            prefix = pl.reg.select(contiguous, value, prefix)
                        count = pl.reg.reduce_max(last, mask)
                        stop = pl.reg.reduce_min(prefix, mask)
                        # A larger cache row still works through the ordinary sparse gather.
                        one = pl.reg.full_mask(lanes=1)
                        zero = pl.reg.broadcast(0, lanes=1, dtype=pl.INT32)
                        unsigned_id = pl.reg.interpret_cast(first_id, dtype=pl.UINT32)
                        fits = pl.reg.compares(unsigned_id, pl.cast(DIRECT_ROW_LIMIT, pl.UINT32), one, predicate="lt")
                        safe_start = pl.reg.select(fits, first_id, zero)
                        safe_stop = pl.reg.select(fits, stop, zero)
                        step_count = pl.reg.shift_rights(count, 6, one)
                        step_stop = pl.reg.shift_rights(safe_stop, 6, one)
                        low = pl.reg.add(step_count, pl.reg.shift_lefts(step_stop, 4, one), one)
                        packed_start = pl.reg.add(low, pl.reg.shift_lefts(safe_start, 8, one), one)
                        packed_end = pl.reg.add(packed_start, direct_window, one)
                        _end = pl.reg.store(end, row * 8, pl.reg.broadcast(packed_end, lanes=8, dtype=pl.INT32))
            else:
                with pl.reg_scope(auto_sync=False):
                    full = pl.reg.broadcast(PANEL_COUNT, lanes=64, dtype=pl.INT32)
                    for chunk in pl.hardware_loop(SCAN_ROWS * 8 // 64):
                        _all = pl.reg.store(end, chunk * 64, full)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 6)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 6)
            tile = pl.set_validshape(pl.tile.reshape(end, [SCAN_ROWS, 8]), count_rows, 8)
            pl.store(tile, [first, 0], bounds)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 6)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 6)
    return bounds


@pl.jit.inline(auto_scope=False)
def _panel_plan(bounds: pl.Tensor, token: pl.Scalar[pl.INDEX], keys: pl.Scalar[pl.INDEX], packed: pl.constexpr):
    """Return the live key count, compressed prefix end, its first row and the window flag."""
    count = keys
    direct_end = pl.cast(0, pl.INDEX)
    direct_base = pl.cast(0, pl.INDEX)
    direct_window = pl.cast(0, pl.INDEX)
    if not packed:
        if keys == WINDOW_KEYS + INDEX_TOPK:
            header = pl.cast(pl.tensor.read(bounds, [token, 0], cache=pl.CachePolicy.DCACHE_BYPASS), pl.INDEX)
            count = (header & 15) * KEY_TILE
            direct_end = ((header >> 4) & 15) * KEY_TILE
            direct_base = (header >> 8) & (DIRECT_ROW_LIMIT - 1)
            direct_window = header >> 30
    return count, direct_end, direct_base, direct_window


@pl.jit.inline(auto_scope=False)
def _needs_flush(flags: pl.Tensor, stamp: pl.Scalar[pl.INT32], worker: pl.Scalar[pl.INDEX], block: pl.Scalar[pl.INDEX]):
    # Each panel owns one aligned block. The two AIVs atomically add
    # the same bit, so either one or two contributions request a flush.
    observed = pl.tensor.read(flags, [worker, block * 8], cache=pl.CachePolicy.DCACHE_BYPASS)
    return pl.cast((observed & stamp) != 0, pl.INT32)


@pl.jit.inline(auto_scope=False)
def _cube_qk(
    scores: pl.Tile[
        [HEAD_TILE, KEY_TILE], pl.FP32, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=1024),
    ],
    query: pl.Tile[[LOCAL_H, 2 * HEAD_DIM], pl.BF16, pl.Mem.Mat],
    qbase: pl.Scalar[pl.INDEX],
    kv: pl.Tile[[kv_rows, HEAD_DIM], pl.BF16, pl.Mem.Mat], kbase: pl.Scalar[pl.INDEX], kv_rows: pl.constexpr,  # noqa: F821
    width: pl.constexpr, lead: pl.constexpr,
    a0: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Left],
    a1: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Left],
    a2: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Left],
    a3: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Left],
):
    pl.static_assert(4 * width == HEAD_DIM, "Four QK fragments must cover the head dimension")
    score = pl.tile.create([LOCAL_H, KEY_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    keys_t = pl.tile.transpose_view(kv)
    # Consecutive QK groups rotate past the previous P tile. Each V fragment
    # reuses the corresponding K slot once that fragment's MMAD retires.
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
    q0 = pl.tile.extract_into(a0, query, 0, qbase)
    k0 = pl.tile.extract(keys_t, 0, kbase, [width, KEY_TILE], target_memory=pl.Mem.Right)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
    q1 = pl.tile.extract_into(a1, query, 0, qbase + width)
    k1 = pl.tile.extract(keys_t, width, kbase, [width, KEY_TILE], target_memory=pl.Mem.Right)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 2)
    q2 = pl.tile.extract_into(a2, query, 0, qbase + 2 * width)
    k2 = pl.tile.extract(keys_t, 2 * width, kbase, [width, KEY_TILE], target_memory=pl.Mem.Right)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 2)
    if lead:
        slot = qbase // HEAD_DIM
        pl.system.wait_intra_block(pl.cast(QUERY_READY + slot, pl.INT32), pipe=pl.PipeType.MTE1)
        pl.system.wait_intra_block(pl.cast(QUERY_READY + LANE_EVENT_OFFSET + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 3)
    q3 = pl.tile.extract_into(a3, query, 0, qbase + 3 * width)
    k3 = pl.tile.extract(keys_t, 3 * width, kbase, [width, KEY_TILE], target_memory=pl.Mem.Right)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 3)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
    score = pl.tile.matmul_acc(score, q0, k0, init_cond=True)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
    score = pl.tile.matmul_acc(score, q1, k1, init_cond=False)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 2)
    score = pl.tile.matmul_acc(score, q2, k2, init_cond=False)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 2)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 3)
    score = pl.tile.matmul_acc(score, q3, k3, init_cond=False)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 3)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
    pl.system.wait_intra_block(QK_EVENT, pipe=pl.PipeType.FIX)
    pl.system.wait_intra_block(QK_EVENT + LANE_EVENT_OFFSET, pipe=pl.PipeType.FIX)
    pl.system.tpush_to_aiv(score, split=1, dst=scores)
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    pl.system.set_intra_block(QK_EVENT, pipe=pl.PipeType.FIX)
    pl.system.set_intra_block(QK_EVENT + LANE_EVENT_OFFSET, pipe=pl.PipeType.FIX)


@pl.jit.inline(auto_scope=False)
def _cube_pv(
    pv_box: pl.Tile[[HEAD_TILE, HEAD_DIM], pl.FP32, pl.Mem.Vec],
    acc: pl.Tile[[LOCAL_H, HEAD_DIM], pl.FP32, pl.Mem.Acc],
    kv: pl.Tile[[kv_rows, HEAD_DIM], pl.BF16, pl.Mem.Mat], kbase: pl.Scalar[pl.INDEX], kv_rows: pl.constexpr,  # noqa: F821
    flags: pl.Tensor, stamp: pl.Scalar[pl.INT32], worker: pl.Scalar[pl.INDEX], block: pl.Scalar[pl.INDEX], width: pl.constexpr,
    left: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Left],
):
    """Flush L0C before adding a panel in a new reference frame on either AIV."""
    pl.static_assert(4 * width == HEAD_DIM, "Four PV fragments must cover the head dimension")
    pl.static_assert(KEY_TILE * HEAD_DIM * 2 <= 64 * 1024, "PV fragments exceed A5 L0B capacity")
    # Keep all four L0B slots live from the start. A fresh allocation at
    # each extract can reuse the previous slot and serialize MTE1 with MMAD.
    b0 = pl.tile.create([KEY_TILE, width], pl.BF16, target_memory=pl.Mem.Right)
    b1 = pl.tile.create([KEY_TILE, width], pl.BF16, target_memory=pl.Mem.Right)
    b2 = pl.tile.create([KEY_TILE, width], pl.BF16, target_memory=pl.Mem.Right)
    b3 = pl.tile.create([KEY_TILE, width], pl.BF16, target_memory=pl.Mem.Right)
    # Load V0 before waiting for P. Both use fragment zero's release.
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
    v0 = pl.tile.extract_into(b0, kv, kbase, 0)
    prob = pl.system.tpop_from_aiv(shape=[LOCAL_H, KEY_TILE], dtype=pl.BF16, split=1, id=2)
    lhs_slot = pl.tile.slice(left, [LOCAL_H, KEY_TILE], [0, 0])
    lhs = pl.tile.extract_into(lhs_slot, prob, 0, 0)
    pl.system.tfree_to_aiv(prob, id=2)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
    v1 = pl.tile.extract_into(b1, kv, kbase, 1 * width)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 2)
    v2 = pl.tile.extract_into(b2, kv, kbase, 2 * width)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 2)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 3)
    v3 = pl.tile.extract_into(b3, kv, kbase, 3 * width)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 3)
    reset = pl.cast(1, pl.INT32)
    if block > 0:
        pl.system.wait_intra_block(RESCALE_EVENT, pipe=pl.PipeType.S)
        pl.system.wait_intra_block(RESCALE_EVENT + LANE_EVENT_OFFSET, pipe=pl.PipeType.S)
        # Both lanes have published this panel. Read its counter in parallel.
        pl.system.set_intra_block(RESCALE_EVENT, pipe=pl.PipeType.S)
        pl.system.set_intra_block(RESCALE_EVENT + LANE_EVENT_OFFSET, pipe=pl.PipeType.S)
        reset = _needs_flush(flags, stamp, worker, block)
        if reset > 0:
            pl.system.wait_intra_block(PV_EVENT, pipe=pl.PipeType.FIX)
            pl.system.wait_intra_block(PV_EVENT + LANE_EVENT_OFFSET, pipe=pl.PipeType.FIX)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1)
            pl.system.tpush_to_aiv(acc, split=1, dst=pv_box)
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
            pl.system.set_intra_block(PV_EVENT, pipe=pl.PipeType.FIX)
            pl.system.set_intra_block(PV_EVENT + LANE_EVENT_OFFSET, pipe=pl.PipeType.FIX)
    frag0 = pl.tile.slice(acc, [LOCAL_H, width], [0, 0])
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
    _pv0 = pl.tile.matmul_acc(frag0, lhs, v0, init_cond=reset > 0)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
    frag1 = pl.tile.slice(acc, [LOCAL_H, width], [0, width])
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
    _pv1 = pl.tile.matmul_acc(frag1, lhs, v1, init_cond=reset > 0)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
    frag2 = pl.tile.slice(acc, [LOCAL_H, width], [0, 2 * width])
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 2)
    _pv2 = pl.tile.matmul_acc(frag2, lhs, v2, init_cond=reset > 0)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 2)
    frag3 = pl.tile.slice(acc, [LOCAL_H, width], [0, 3 * width])
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 3)
    _pv3 = pl.tile.matmul_acc(frag3, lhs, v3, init_cond=reset > 0)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 3)
    return acc


@pl.jit.inline(auto_scope=False)
def _take_kv(slot: pl.Scalar[pl.INDEX]):
    pl.system.wait_intra_block(pl.cast(KV_EVENT + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.wait_intra_block(pl.cast(KV_EVENT + LANE_EVENT_OFFSET + slot, pl.INT32), pipe=pl.PipeType.MTE1)


@pl.jit.inline(auto_scope=False)
def _release_kv(slot: pl.Scalar[pl.INDEX]):
    pl.system.set_intra_block(pl.cast(KV_EVENT + slot, pl.INT32), pipe=pl.PipeType.MTE1)
    pl.system.set_intra_block(pl.cast(KV_EVENT + LANE_EVENT_OFFSET + slot, pl.INT32), pipe=pl.PipeType.MTE1)


@pl.jit.inline(auto_scope=False)
def _prefill_step(
    scores: pl.Tile[
        [HEAD_TILE, KEY_TILE], pl.FP32, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=1024),
    ],
    pv_box: pl.Tile[[HEAD_TILE, HEAD_DIM], pl.FP32, pl.Mem.Vec],
    acc: pl.Tile[[LOCAL_H, HEAD_DIM], pl.FP32, pl.Mem.Acc],
    query: pl.Tile[[LOCAL_H, 2 * HEAD_DIM], pl.BF16, pl.Mem.Mat], qbase: pl.Scalar[pl.INDEX],
    kv_ring: pl.Tile[[KV_SLOTS * KEY_TILE, HEAD_DIM], pl.BF16, pl.Mem.Mat],
    kv: pl.Tensor, flags: pl.Tensor, stamp: pl.Scalar[pl.INT32], control_row: pl.Scalar[pl.INDEX],
    block: pl.Scalar[pl.INDEX], current: pl.Scalar[pl.INDEX], panels: pl.Scalar[pl.INDEX],
    direct_window: pl.Scalar[pl.INDEX], direct_end: pl.Scalar[pl.INDEX], direct_base: pl.Scalar[pl.INDEX],
    has_next: pl.Scalar[pl.INT32], packed: pl.constexpr,
    left0: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Left],
    left1: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Left],
    left2: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Left],
    left3: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Left],
):
    """Consume QK[j] and PV[j-1], then prefetch the next user of the released L1 slot."""
    following = (block - 1) % (KV_SLOTS - 1) + 1
    if block >= 2 and block * KEY_TILE < direct_end:
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, following)
    elif block > 1 or direct_window == 0:
        _take_kv(following)
    _cube_qk(scores, query, qbase, kv_ring, following * KEY_TILE, KV_SLOTS * KEY_TILE, 128, False, left0, left1, left2, left3)
    acc = _cube_pv(pv_box, acc, kv_ring, current * KEY_TILE, KV_SLOTS * KEY_TILE, flags, stamp, control_row, block - 1, 128, left0)
    if block == 1:
        if has_next > 0:
            _release_kv(pl.cast(0, pl.INDEX))
    else:
        # A direct successor stays on MTE2. Only an AIV writer will consume a credit.
        successor = block + KV_SLOTS - 2
        if successor * KEY_TILE < direct_end:
            direct_row = direct_base + successor * KEY_TILE - WINDOW_KEYS
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
            if not packed:
                _next_k = pl.tile.gather_row(kv_ring, kv, [current * KEY_TILE, 0], [direct_row, 0], [KEY_TILE, HEAD_DIM])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, current)
        elif successor < panels:
            _release_kv(current)
    return acc, following


@pl.jit.incore(level=pl.Level.AIC)
def _mla_cube(
    q: pl.Tensor,
    kv: pl.Tensor,
    indices: pl.Tensor,
    ci: pl.Tensor,
    bounds: pl.Tensor,
    flags: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    keys: pl.Scalar[pl.INDEX],
    packed: pl.constexpr,
):
    """Keep the rotated query and each shared K/V panel in L1 through both products."""
    pl.func_attr({"split_aiv": True})
    query_buf: pl.Ptr = pl.system.reserve_buffer(name="query", size=QUERY_BUFFER_BYTES)
    if packed:
        kv_pipe = pl.system.reserve_buffer(name="kv", size=KV_BUFFER_BYTES)
    else:
        kv_buf: pl.Ptr = pl.system.reserve_buffer(name="kv", size=KV_BUFFER_BYTES)
    prob_buf = pl.system.reserve_buffer(name="prob", size=PROB_BYTES)
    # Match the first two named Vec allocations on the AIV. FIX writes
    # NZ1024 scores at byte 0 and ND partial or final values at byte 8192.
    scores: pl.Tile[
        [HEAD_TILE, KEY_TILE], pl.FP32, pl.MemRef("A_Scores"), pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=1024),
    ] = pl.tile.create([HEAD_TILE, KEY_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    pv_box: pl.Tile[
        [HEAD_TILE, HEAD_DIM], pl.FP32, pl.MemRef("B_Values"), pl.Mem.Vec,
    ] = pl.tile.create([HEAD_TILE, HEAD_DIM], pl.FP32, target_memory=pl.Mem.Vec)
    query_ring = pl.tile.from_buffer(query_buf, [LOCAL_H, 2 * HEAD_DIM], pl.BF16)
    if not packed:
        kv_ring = pl.tile.from_buffer(kv_buf, [KV_SLOTS * KEY_TILE, HEAD_DIM], pl.BF16)
    if packed:
        pl.system.aic_initialize_pipe(v2c_consumer_buf=kv_pipe, dir_mask=2, slot_size=KV_BYTES, slot_num=KV_SLOTS, id=1)
    pl.system.aic_initialize_pipe(v2c_consumer_buf=prob_buf, dir_mask=2, slot_size=PROB_BYTES, slot_num=1, id=2)
    first, last, step = _query_range(active, packed)
    qrows = pl.tensor.view(q, [pl.tensor.dim(q, 0) * LOCAL_H, HEAD_DIM])
    left0 = pl.tile.create([LOCAL_H, 128], pl.BF16, target_memory=pl.Mem.Left)
    left1 = pl.tile.create([LOCAL_H, 128], pl.BF16, target_memory=pl.Mem.Left)
    left2 = pl.tile.create([LOCAL_H, 128], pl.BF16, target_memory=pl.Mem.Left)
    left3 = pl.tile.create([LOCAL_H, 128], pl.BF16, target_memory=pl.Mem.Left)
    # Hold two Q slots. The previous row's MTE1->MTE2 handoff retires
    # the slot we refill here before its next use two rows later.
    if first < last:
        _qfirst = pl.tile.gather_row(query_ring, qrows, [0, 0], [first * LOCAL_H, 0], [LOCAL_H, HEAD_DIM - 64],
                                     cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
    # Explicit synchronization covers the complete AIC loop. The MTE1/M
    # events are indexed by the physical 16 KiB K/V fragments. FIX uses
    # event 0 for QK and event 1 for partial and final PV writebacks.
    for token in pl.range(first, last, step):
        for fragment in pl.unroll(4):
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, fragment)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        count, direct_end, direct_base, direct_window = _panel_plan(bounds, token, keys, packed)
        # The AIC loads columns 0..447. Both AIVs insert their rotated 32 x 64
        # tails into disjoint rows of the same NZ slot before its last extract.
        slot = ((token - first) // step) & 1
        qbase = slot * HEAD_DIM
        query = query_ring
        acc = pl.tile.create([LOCAL_H, HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        epoch = (token - first) // step
        stamp = pl.cast(3 << ((epoch & 7) * 2), pl.INT32)
        control_row = pl.tile.get_block_idx() * 2 + ((epoch >> 3) & 1)
        if packed:
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            if token + step < last:
                _qnext = pl.tile.gather_row(query_ring, qrows, [0, HEAD_DIM - qbase],
                                            [(token + step) * LOCAL_H, 0], [LOCAL_H, HEAD_DIM - 64],
                                            cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            # Decode has either ten panels or the two sliding-window panels.
            # Keep a one-panel QK lead. Each TPOP and TFREE must use the same
            # SSA value, so the overlapping KV lifetimes are spelled out here.
            if count == KEY_TILE * PANEL_COUNT:
                kv0 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv0, pl.cast(0, pl.INDEX), KEY_TILE, 128, True, left0, left1, left2, left3)
                kv1 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv1, pl.cast(0, pl.INDEX), KEY_TILE, 128, False, left0, left1, left2, left3)
                acc = _cube_pv(pv_box, acc, kv0, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(0, pl.INDEX), 128, left0)
                pl.system.tfree_to_aiv(kv0, id=1)
                kv2 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv2, pl.cast(0, pl.INDEX), KEY_TILE, 128, False, left1, left2, left3, left0)
                acc = _cube_pv(pv_box, acc, kv1, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(1, pl.INDEX), 128, left1)
                pl.system.tfree_to_aiv(kv1, id=1)
                kv3 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv3, pl.cast(0, pl.INDEX), KEY_TILE, 128, False, left2, left3, left0, left1)
                acc = _cube_pv(pv_box, acc, kv2, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(2, pl.INDEX), 128, left2)
                pl.system.tfree_to_aiv(kv2, id=1)
                kv4 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv4, pl.cast(0, pl.INDEX), KEY_TILE, 128, False, left3, left0, left1, left2)
                acc = _cube_pv(pv_box, acc, kv3, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(3, pl.INDEX), 128, left3)
                pl.system.tfree_to_aiv(kv3, id=1)
                kv5 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv5, pl.cast(0, pl.INDEX), KEY_TILE, 128, False, left0, left1, left2, left3)
                acc = _cube_pv(pv_box, acc, kv4, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(4, pl.INDEX), 128, left0)
                pl.system.tfree_to_aiv(kv4, id=1)
                kv6 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv6, pl.cast(0, pl.INDEX), KEY_TILE, 128, False, left1, left2, left3, left0)
                acc = _cube_pv(pv_box, acc, kv5, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(5, pl.INDEX), 128, left1)
                pl.system.tfree_to_aiv(kv5, id=1)
                kv7 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv7, pl.cast(0, pl.INDEX), KEY_TILE, 128, False, left2, left3, left0, left1)
                acc = _cube_pv(pv_box, acc, kv6, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(6, pl.INDEX), 128, left2)
                pl.system.tfree_to_aiv(kv6, id=1)
                kv8 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv8, pl.cast(0, pl.INDEX), KEY_TILE, 128, False, left3, left0, left1, left2)
                acc = _cube_pv(pv_box, acc, kv7, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(7, pl.INDEX), 128, left3)
                pl.system.tfree_to_aiv(kv7, id=1)
                kv9 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv9, pl.cast(0, pl.INDEX), KEY_TILE, 128, False, left0, left1, left2, left3)
                acc = _cube_pv(pv_box, acc, kv8, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(8, pl.INDEX), 128, left0)
                pl.system.tfree_to_aiv(kv8, id=1)
                output = _cube_pv(pv_box, acc, kv9, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(9, pl.INDEX), 128, left1)
                pl.system.tfree_to_aiv(kv9, id=1)
            else:
                kv0 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv0, pl.cast(0, pl.INDEX), KEY_TILE, 128, True, left0, left1, left2, left3)
                kv1 = pl.system.tpop_from_aiv(shape=[KEY_TILE, HEAD_DIM], dtype=pl.BF16, split=1, id=1)
                _cube_qk(scores, query, qbase, kv1, pl.cast(0, pl.INDEX), KEY_TILE, 128, False, left0, left1, left2, left3)
                acc = _cube_pv(pv_box, acc, kv0, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(0, pl.INDEX), 128, left0)
                pl.system.tfree_to_aiv(kv0, id=1)
                output = _cube_pv(pv_box, acc, kv1, pl.cast(0, pl.INDEX), KEY_TILE, flags, stamp, control_row, pl.cast(1, pl.INDEX), 128, left1)
                pl.system.tfree_to_aiv(kv1, id=1)
        else:
            # The prefill scan can trim to any length from two to ten.
            # Return a slot only when another panel will wait for that credit.
            first_slot = pl.cast(0, pl.INDEX)
            # The AIC owns both dense window slots. AIVs still consume the previous slot-0 credit.
            if direct_window > 0:
                window_row = pl.cast(pl.tensor.read(indices, [token, 0], cache=pl.CachePolicy.DCACHE_BYPASS), pl.INDEX)
                _window_load = pl.tile.gather_row(kv_ring, kv, [0, 0], [window_row, 0], [WINDOW_KEYS, HEAD_DIM])
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
            if direct_end > WINDOW_KEYS:
                _prefix2 = pl.tile.gather_row(kv_ring, kv, [2 * KEY_TILE, 0], [direct_base, 0], [KEY_TILE, HEAD_DIM])
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2)
            if direct_end > WINDOW_KEYS + KEY_TILE:
                _prefix3 = pl.tile.gather_row(kv_ring, kv, [3 * KEY_TILE, 0], [direct_base + KEY_TILE, 0], [KEY_TILE, HEAD_DIM])
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 3)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
            if direct_window == 0:
                _take_kv(first_slot)
            _cube_qk(scores, query, qbase, kv_ring, first_slot, KV_SLOTS * KEY_TILE, 128, True, left0, left1, left2, left3)
            panels = count // KEY_TILE
            current = first_slot
            # P[j] lives in the first left slot of QK[j+1]. Rotate it to
            # the last slot of QK[j+2], so only its final extract waits for PV[j].
            has_next = pl.cast(token + step < last, pl.INT32)
            for base in pl.range(1, panels, 4):
                if base < panels:
                    acc, current = _prefill_step(
                        scores, pv_box, acc, query, qbase, kv_ring, kv, flags, stamp, control_row,
                        base, current, panels, direct_window, direct_end, direct_base, has_next, packed,
                        left0, left1, left2, left3,
                    )
                if base + 1 < panels:
                    acc, current = _prefill_step(
                        scores, pv_box, acc, query, qbase, kv_ring, kv, flags, stamp, control_row,
                        base + 1, current, panels, direct_window, direct_end, direct_base, has_next, packed,
                        left1, left2, left3, left0,
                    )
                if base + 2 < panels:
                    acc, current = _prefill_step(
                        scores, pv_box, acc, query, qbase, kv_ring, kv, flags, stamp, control_row,
                        base + 2, current, panels, direct_window, direct_end, direct_base, has_next, packed,
                        left2, left3, left0, left1,
                    )
                if base + 3 < panels:
                    acc, current = _prefill_step(
                        scores, pv_box, acc, query, qbase, kv_ring, kv, flags, stamp, control_row,
                        base + 3, current, panels, direct_window, direct_end, direct_base, has_next, packed,
                        left3, left0, left1, left2,
                    )
            if token + step < last:
                _qnext = pl.tile.gather_row(query_ring, qrows, [0, HEAD_DIM - qbase],
                                            [(token + step) * LOCAL_H, 0], [LOCAL_H, HEAD_DIM - 64],
                                            cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 4)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 4)
            output = _cube_pv(pv_box, acc, kv_ring, current * KEY_TILE, KV_SLOTS * KEY_TILE, flags, stamp, control_row, panels - 1, 128, left0)
        if token + step < last:
            # The next query may issue a direct L1 fill before its first extract.
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
        # A tail rescale can occupy the only PV slot. Return the query credit
        # before waiting for that slot so the AIV can prime the next query.
        if token + 2 * step < last:
            pl.system.set_intra_block(pl.cast(QUERY_FREE + slot, pl.INT32), pipe=pl.PipeType.MTE1)
            pl.system.set_intra_block(pl.cast(QUERY_FREE + LANE_EVENT_OFFSET + slot, pl.INT32), pipe=pl.PipeType.MTE1)
        pl.system.wait_intra_block(PV_EVENT, pipe=pl.PipeType.FIX)
        pl.system.wait_intra_block(PV_EVENT + LANE_EVENT_OFFSET, pipe=pl.PipeType.FIX)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1)
        pl.system.tpush_to_aiv(output, split=1, dst=pv_box)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        for fragment in pl.unroll(4):
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, fragment)
        pl.system.set_intra_block(PV_EVENT, pipe=pl.PipeType.FIX)
        pl.system.set_intra_block(PV_EVENT + LANE_EVENT_OFFSET, pipe=pl.PipeType.FIX)
    # Drain the final empty-slot credits, also when this worker is idle.
    pl.system.wait_intra_block(PV_EVENT, pipe=pl.PipeType.FIX)
    pl.system.wait_intra_block(PV_EVENT + LANE_EVENT_OFFSET, pipe=pl.PipeType.FIX)
    pl.system.wait_intra_block(QK_EVENT, pipe=pl.PipeType.FIX)
    pl.system.wait_intra_block(QK_EVENT + LANE_EVENT_OFFSET, pipe=pl.PipeType.FIX)
    # Drain the cube after its last query. The AIV wrapper drains the vector
    # pipeline before it restores CTRL and dispatches the scale transpose.
    pl.system.barrier(pipe=pl.PipeType.ALL)


@pl.jit.inline(auto_scope=False)
def _rotate_and_unpack(
    raw: pl.Tile[[KEY_TILE // 2, CACHE_ROW_TILE], pl.UINT8, pl.Mem.Vec],
    src: pl.Tile[[HEAD_TILE * 64], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
):
    """Combine the first FP8 window unpack and query rotation in the same vector function."""
    nz: pl.Tile[
        [HEAD_TILE, 64], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ] = pl.tile.create([HEAD_TILE, 64], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    out: pl.Tile[
        [KEY_TILE // 2, HEAD_DIM], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ] = pl.tile.create([KEY_TILE // 2, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    flat = pl.tile.reshape(raw, [KEY_TILE // 2 * CACHE_ROW_TILE])
    fp8 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(flat, pl.INT8), pl.FP8E4M3FN)
    sfwords = pl.tile.create([KEY_TILE // 2 * 16], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        mask = pl.reg.full_mask(lanes=128)
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        row_ids = pl.reg.shift_rights(lane, 4, mask)
        row_offsets = pl.reg.muls(row_ids, CACHE_ROW_TILE - 16, mask)
        offsets = pl.reg.add(row_offsets, lane, mask)
        for group in pl.hardware_loop(KEY_TILE // 16):
            base = group * 8 * CACHE_ROW_TILE + HEAD_DIM
            codes = pl.reg.gather(flat, offsets, mask, base_offset=base)
            clamped = pl.reg.minimums(codes, 224, mask)
            bits = pl.reg.shift_lefts(clamped, 7, mask)
            _sf = pl.reg.store(sfwords, group * 128, bits)
        pl.reg.mem_bar("VST_VLD")
        for row in pl.hardware_loop(KEY_TILE // 2):
            for half in pl.unroll(2):
                eight = pl.reg.load(sfwords, row * 16 + half * 8, lanes=8)
                groups = pl.reg.group_broadcast(eight, lanes=128)
                lo, hi = pl.reg.intlv(groups, groups)
                scale0 = pl.reg.interpret_cast(lo, dtype=pl.BF16)
                scale1 = pl.reg.interpret_cast(hi, dtype=pl.BF16)
                start = row * CACHE_ROW_TILE + half * 256
                src0 = pl.reg.load(fp8, start, lanes=128)
                src1 = pl.reg.load(fp8, start + 128, lanes=128)
                v0 = pl.reg.convert(src0, dtype=pl.BF16)
                v1 = pl.reg.convert(src1, dtype=pl.BF16)
                y0 = pl.reg.mul(v0, scale0, mask)
                y1 = pl.reg.mul(v1, scale1, mask)
                offset0 = row * 16 + half * 256 * (KEY_TILE // 2 + 1)
                offset1 = offset0 + 128 * (KEY_TILE // 2 + 1)
                _low = pl.reg.store(out, offset0, y0, mask, block_stride=KEY_TILE // 2 + 1)
                _high = pl.reg.store(out, offset1, y1, mask, block_stride=KEY_TILE // 2 + 1)
        rope_half = pl.reg.active_mask(32, lanes=64)
        rope_idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        rope_c = pl.reg.gather(cosine, rope_idx, rope_half)
        rope_s = pl.reg.gather(sine, rope_idx, rope_half)
        for row in pl.hardware_loop(HEAD_TILE):
            rope_tail = pl.reg.load(src, row * 64, lanes=64)
            rope_value = pl.reg.convert(rope_tail, dtype=pl.FP32)
            rope_even, rope_odd = pl.reg.dintlv(rope_value, rope_value)
            rope_real = pl.reg.mula(pl.reg.mul(rope_odd, pl.reg.neg(rope_s, rope_half), rope_half), rope_even, rope_c, rope_half)
            rope_imag = pl.reg.mula(pl.reg.mul(rope_even, rope_s, rope_half), rope_odd, rope_c, rope_half)
            rope_rotated, _rope_unused = pl.reg.intlv(rope_real, rope_imag)
            rope_tail_out = pl.reg.convert(rope_rotated, dtype=pl.BF16, rounding="R", saturate=False)
            _rope_tail = pl.reg.store(nz, row * 16, rope_tail_out, block_stride=HEAD_TILE + 1)
    return out, nz


@pl.jit.inline(auto_scope=False)
def _pack_query(
    src: pl.Tile[[HEAD_TILE * 64], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
):
    """Rotate the final 64 directly into NZ. The AIC owns the prefix."""
    nz: pl.Tile[
        [HEAD_TILE, 64], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ] = pl.tile.create([HEAD_TILE, 64], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        half = pl.reg.active_mask(32, lanes=64)
        idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        c = pl.reg.gather(cosine, idx, half)
        s = pl.reg.gather(sine, idx, half)
        for row in pl.hardware_loop(HEAD_TILE):
            tail = pl.reg.load(src, row * 64, lanes=64)
            value = pl.reg.convert(tail, dtype=pl.FP32)
            even, odd = pl.reg.dintlv(value, value)
            real = pl.reg.mula(pl.reg.mul(odd, pl.reg.neg(s, half), half), even, c, half)
            imag = pl.reg.mula(pl.reg.mul(even, s, half), odd, c, half)
            rotated, _unused = pl.reg.intlv(real, imag)
            out = pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False)
            _tail = pl.reg.store(nz, row * 16, out, block_stride=HEAD_TILE + 1)
    return nz


@pl.jit.inline(auto_scope=False)
def _unpack_fp8_panel(
    raw: pl.Tile[[KEY_TILE // 2, CACHE_ROW_TILE], pl.UINT8, pl.Mem.Vec],
):
    """Gather UE8M0 scales from eight rows and decode the window directly into NZ."""
    out: pl.Tile[
        [KEY_TILE // 2, HEAD_DIM], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ] = pl.tile.create([KEY_TILE // 2, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    flat = pl.tile.reshape(raw, [KEY_TILE // 2 * CACHE_ROW_TILE])
    fp8 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(flat, pl.INT8), pl.FP8E4M3FN)
    sfwords = pl.tile.create([KEY_TILE // 2 * 16], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        mask = pl.reg.full_mask(lanes=128)
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        row_ids = pl.reg.shift_rights(lane, 4, mask)
        row_offsets = pl.reg.muls(row_ids, CACHE_ROW_TILE - 16, mask)
        offsets = pl.reg.add(row_offsets, lane, mask)
        for group in pl.hardware_loop(KEY_TILE // 16):
            base = group * 8 * CACHE_ROW_TILE + HEAD_DIM
            codes = pl.reg.gather(flat, offsets, mask, base_offset=base)
            clamped = pl.reg.minimums(codes, 224, mask)
            bits = pl.reg.shift_lefts(clamped, 7, mask)
            _sf = pl.reg.store(sfwords, group * 128, bits)
        pl.reg.mem_bar("VST_VLD")
        for row in pl.hardware_loop(KEY_TILE // 2):
            for half in pl.unroll(2):
                eight = pl.reg.load(sfwords, row * 16 + half * 8, lanes=8)
                groups = pl.reg.group_broadcast(eight, lanes=128)
                lo, hi = pl.reg.intlv(groups, groups)
                scale0 = pl.reg.interpret_cast(lo, dtype=pl.BF16)
                scale1 = pl.reg.interpret_cast(hi, dtype=pl.BF16)
                start = row * CACHE_ROW_TILE + half * 256
                src0 = pl.reg.load(fp8, start, lanes=128)
                src1 = pl.reg.load(fp8, start + 128, lanes=128)
                v0 = pl.reg.convert(src0, dtype=pl.BF16)
                v1 = pl.reg.convert(src1, dtype=pl.BF16)
                y0 = pl.reg.mul(v0, scale0, mask)
                y1 = pl.reg.mul(v1, scale1, mask)
                offset0 = row * 16 + half * 256 * (KEY_TILE // 2 + 1)
                offset1 = offset0 + 128 * (KEY_TILE // 2 + 1)
                _low = pl.reg.store(out, offset0, y0, mask, block_stride=KEY_TILE // 2 + 1)
                _high = pl.reg.store(out, offset1, y1, mask, block_stride=KEY_TILE // 2 + 1)
    return out


@pl.jit.inline(auto_scope=False)
def _pack_nz(src: pl.Tile[[LANE_WIDTH], pl.BF16, pl.Mem.Vec]):
    """Interleave 16-element blocks from 32 rows with a one-row NZ pad."""
    nz: pl.Tile[
        [HEAD_TILE, HEAD_DIM], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ] = pl.tile.create([HEAD_TILE, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        for row in pl.hardware_loop(HEAD_TILE):
            for frag in pl.unroll(HEAD_DIM // 128):
                data = pl.reg.load(src, row * HEAD_DIM + frag * 128, lanes=128)
                offset = row * 16 + frag * 128 * (HEAD_TILE + 1)
                _stored = pl.reg.store(nz, offset, data, block_stride=HEAD_TILE + 1)
    return nz


@pl.jit.inline(auto_scope=False)
def _sort_indices(
    ids: pl.Tile[[INDEX_TOPK + WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    bases: pl.Tile[[BASE_WORDS], pl.INT32, pl.Mem.Vec],
    start: pl.Scalar[pl.INDEX], length: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX], read_start: pl.Scalar[pl.INDEX],
):
    """Sort each pair and classify this lane's DMA while its indices are in registers."""
    limit = pl.cast(rows, pl.UINT32)
    # Each iteration owns one 64-key block and one base. No loop-carried UB dependency.
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=KEY_TILE)
        one = pl.reg.full_mask(lanes=1)
        missing = pl.reg.broadcast(-1, lanes=KEY_TILE, dtype=pl.INT32)
        row_mask = pl.reg.mask_xor(
            pl.reg.active_mask(lane * (KEY_TILE // 2), lanes=KEY_TILE),
            pl.reg.active_mask((lane + 1) * (KEY_TILE // 2), lanes=KEY_TILE),
        )
        pair_mask = pl.reg.mask_xor(
            pl.reg.active_mask(lane * (KEY_TILE // 4), lanes=KEY_TILE),
            pl.reg.active_mask((lane + 1) * (KEY_TILE // 4), lanes=KEY_TILE),
        )
        offsets = pl.reg.index_gen(pl.cast(0 - lane * (KEY_TILE // 2), pl.INT32), lanes=KEY_TILE, dtype=pl.INT32)
        for block in pl.hardware_loop(length // KEY_TILE):
            slot = pl.reg.load(ids, read_start + block * KEY_TILE, lanes=KEY_TILE)
            unsigned = pl.reg.interpret_cast(slot, dtype=pl.UINT32)
            even, odd = pl.reg.dintlv(unsigned, unsigned)
            small = pl.reg.minimum(even, odd, full)
            large = pl.reg.maximum(even, odd, full)
            sorted_ids, _unused = pl.reg.intlv(small, large)
            valid = pl.reg.compares(sorted_ids, limit, full, predicate="lt")
            physical = pl.reg.interpret_cast(sorted_ids, dtype=pl.INT32)
            clean = pl.reg.select(valid, physical, missing)
            _ids = pl.reg.store(ids, start + block * KEY_TILE, clean)
            # Check all lanes here, not only this subblock's gather rows.
            _live = pl.reg.store(bases, PANEL_COUNT + start // KEY_TILE + block, pl.reg.reduce_min(clean, full))

            # A constant row minus its local offset identifies one bulk transfer.
            starts = pl.reg.sub(clean, offsets, full)
            lo = pl.reg.reduce_min(starts, row_mask)
            hi = pl.reg.reduce_max(starts, row_mask)
            same = pl.reg.compare(lo, hi, one, predicate="eq")
            # In unsigned order the larger index certifies both members.
            both = pl.reg.compares(large, limit, full, predicate="lt")
            gaps = pl.reg.interpret_cast(pl.reg.sub(large, small, full), dtype=pl.INT32)
            gap = pl.reg.reduce_min(pl.reg.select(both, gaps, missing), pair_mask)
            complete = pl.reg.compares(gap, 0, one, predicate="ge")
            distinct = pl.reg.compares(gap, 0, one, predicate="gt")
            repeated = pl.reg.broadcast(-2, lanes=1, dtype=pl.INT32)
            paired = pl.reg.broadcast(-3, lanes=1, dtype=pl.INT32)
            holes = pl.reg.broadcast(-1, lanes=1, dtype=pl.INT32)
            fallback = pl.reg.select(complete, pl.reg.select(distinct, paired, repeated), holes)
            _base = pl.reg.store(bases, start // KEY_TILE + block, pl.reg.select(same, lo, fallback))
    return ids, bases


@pl.jit.inline(auto_scope=False)
def _gather_pair(
    raw: pl.Tile[[rows, stride], dtype, pl.Mem.Vec],  # noqa: F821
    cache: pl.Tensor,
    pair: pl.Scalar[pl.INT64],
    row: pl.Scalar[pl.INDEX],
    stride: pl.constexpr,
    width: pl.constexpr,
    dtype: pl.constexpr,
    rows: pl.constexpr,
):
    """The fast path only receives sorted, distinct, in-range row pairs."""
    first = pl.cast(pair, pl.INT32)
    second = pl.cast(pair >> pl.cast(32, pl.INT64), pl.INT32)
    src = pl.cast(first, pl.INDEX)
    step = pl.cast(second - first, pl.INDEX)
    view = pl.tensor.view(cache, [2, pl.tensor.dim(cache, 1)], offsets=[src, 0], steps=[step, 1])
    return pl.tile.gather_row(raw, view, [row, 0], [0, 0], [2, stride], valid_shape=[2, width])


@pl.jit.inline(auto_scope=False)
def _new_raw(stride: pl.constexpr, packed: pl.constexpr):
    """Reserve one raw KV panel per lane."""
    if packed:
        raw = pl.tile.create([KEY_TILE // 2, stride], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    else:
        raw = pl.tile.create([KEY_TILE // 2, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    return raw


@pl.jit.inline(auto_scope=False)
def _gather_rows(
    cache: pl.Tensor,
    ids: pl.Tile[[INDEX_TOPK + WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    start: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
    contiguous: pl.Scalar[pl.INT32],
    stride: pl.constexpr,
    width: pl.constexpr,
    packed: pl.constexpr,
):
    """Gather 32 KV rows. A nonnegative base addresses this lane directly."""
    raw = _new_raw(stride, packed)
    return _gather_into(raw, cache, ids, start, lane, contiguous, pl.cast(0, pl.INDEX),
                        stride, width, KEY_TILE // 2, pl.UINT8 if packed else pl.BF16, packed)


@pl.jit.inline(auto_scope=False)
def _gather_into(
    raw: pl.Tile[[rows, stride], dtype, pl.Mem.Vec],  # noqa: F821
    cache: pl.Tensor,
    ids: pl.Tile[[INDEX_TOPK + WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    start: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
    contiguous: pl.Scalar[pl.INT32],
    dst_row: pl.Scalar[pl.INDEX],
    stride: pl.constexpr,
    width: pl.constexpr,
    rows: pl.constexpr,
    dtype: pl.constexpr,
    packed: pl.constexpr,
):
    """Write one lane's rows into an existing raw KV slot."""
    # gather_row updates its destination in place. Rebinding raw across branches
    # materializes a copy and disconnects a window view from the shared FP4 slots.
    if packed:
        words = pl.tile.reinterpret_view(raw, pl.UINT16, shape=[rows * stride // 2])
        row_words = stride // 2
    else:
        words = pl.tile.reinterpret_view(raw, pl.UINT16, shape=[rows * stride])
        row_words = stride

    if contiguous >= 0:
        src = pl.cast(contiguous, pl.INDEX)
        _load_bulk = pl.tile.gather_row(
            raw, cache, [dst_row, 0], [src, 0], [KEY_TILE // 2, stride], valid_shape=[KEY_TILE // 2, width],
        )
    else:
        # Each aligned little-endian word holds two signed 32-bit fields.
        addresses = pl.tile.reinterpret_view(ids, pl.INT64, shape=[(INDEX_TOPK + WINDOW_KEYS) // 2])
        pair_base = start // 2 + lane * (KEY_TILE // 4)
        if contiguous == -3:
            # Issue independent address loads together before consuming any pair.
            for burst in pl.range(KEY_TILE // 16):
                begin = pair_base + burst * 4
                row = dst_row + burst * 8
                pair0 = pl.tile.read(addresses, [begin])
                pair1 = pl.tile.read(addresses, [begin + 1])
                pair2 = pl.tile.read(addresses, [begin + 2])
                pair3 = pl.tile.read(addresses, [begin + 3])
                _load_pair0 = _gather_pair(raw, cache, pair0, row, stride, width, dtype, rows)
                _load_pair1 = _gather_pair(raw, cache, pair1, row + 2, stride, width, dtype, rows)
                _load_pair2 = _gather_pair(raw, cache, pair2, row + 4, stride, width, dtype, rows)
                _load_pair3 = _gather_pair(raw, cache, pair3, row + 6, stride, width, dtype, rows)
        else:
            # Even duplicate pairs overwrite both rows. Only holes need clearing.
            if contiguous != -2:
                with pl.reg_scope():
                    zero = pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16)
                    for chunk in pl.hardware_loop(HEAD_TILE * row_words // 128):
                        _clear = pl.reg.store(words, dst_row * row_words + chunk * 128, zero)
                # Complete hole initialization before loading valid rows.
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 7)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 7)
            for pair in pl.range(KEY_TILE // 4):
                row = dst_row + pair * 2
                address_pair = pl.tile.read(addresses, [pair_base + pair])
                first = pl.cast(address_pair, pl.INT32)
                second = pl.cast(address_pair >> pl.cast(32, pl.INT64), pl.INT32)
                if first >= 0:
                    src = pl.cast(first, pl.INDEX)
                    if second > first:
                        step = pl.cast(second - first, pl.INDEX)
                        view = pl.tensor.view(cache, [2, pl.tensor.dim(cache, 1)], offsets=[src, 0], steps=[step, 1])
                        _load_valid = pl.tile.gather_row(raw, view, [row, 0], [0, 0], [2, stride], valid_shape=[2, width])
                    else:
                        # Tensor views require a positive step. Repeat equal rows explicitly.
                        for dup in pl.unroll(2):
                            _load_single = pl.tile.gather_row(
                                raw, cache, [row + dup, 0], [src, 0], [1, stride], valid_shape=[1, width],
                            )
    return raw


@pl.jit.inline(auto_scope=False)
def _unpack_fp4_panel(
    raw: pl.Tile[[3 * HEAD_TILE, COMPRESSED_CACHE_BYTES], pl.UINT8, pl.Mem.Vec], offset0: pl.Scalar[pl.INDEX],
):
    """Decode a full 32-row compressed panel and write NZ directly to the V2C source."""
    out: pl.Tile[
        [HEAD_TILE, HEAD_DIM], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ] = pl.tile.create([HEAD_TILE, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    flat = pl.tile.reshape(raw, [3 * HEAD_TILE * COMPRESSED_CACHE_BYTES])
    packed = pl.tile.reinterpret_view(raw, pl.FP4E2M1X2)
    # Each 288-byte row ends in 32 E4M3 scale bytes. Gather eight such
    # blocks as bytes before conversion so no FP4 payload is converted as FP8.
    sfbytes = pl.tile.create([HEAD_TILE * 32], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    sf8 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(sfbytes, pl.INT8), pl.FP8E4M3FN)
    sfwords = pl.tile.create([HEAD_TILE * 32], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    # Disjoint rows need only the explicit barriers between the three passes.
    with pl.reg_scope(auto_sync=False):
        mask = pl.reg.full_mask(lanes=128)
        for chunk in pl.hardware_loop(HEAD_TILE // 8):
            raw_codes = pl.reg.load(flat, offset0 + chunk * 8 * COMPRESSED_CACHE_BYTES + 256, lanes=256, block_stride=9)
            _bytes = pl.reg.store(sfbytes, chunk * 256, raw_codes)
        pl.reg.mem_bar("VST_VLD")
        for part in pl.hardware_loop(HEAD_TILE // 4):
            sf = pl.reg.load(sf8, part * 128, lanes=128)
            sf16 = pl.reg.convert(sf, dtype=pl.BF16)
            _scales = pl.reg.store(sfwords, part * 128, pl.reg.interpret_cast(sf16, dtype=pl.UINT16))
        pl.reg.mem_bar("VST_VLD")
        for row in pl.hardware_loop(HEAD_TILE):
            for frag in pl.unroll(4):
                values = pl.reg.load(packed, offset0 + row * COMPRESSED_CACHE_BYTES + frag * 64, lanes=64)
                v = pl.reg.convert(values, dtype=pl.BF16)
                eight = pl.reg.load(sfwords, row * 32 + frag * 8, lanes=8)
                scales = pl.reg.interpret_cast(pl.reg.group_broadcast(eight, lanes=128), dtype=pl.BF16)
                offset = row * 16 + frag * 128 * (HEAD_TILE + 1)
                _stored = pl.reg.store(out, offset, pl.reg.mul(v, scales, mask), mask, block_stride=HEAD_TILE + 1)
    return out


@pl.jit.inline(auto_scope=False)
def _post_kv(
    kv_ring: pl.Tile[[KV_SLOTS * KEY_TILE, HEAD_DIM], pl.BF16, pl.Mem.Mat],
    panel: pl.Tile[
        [HEAD_TILE, HEAD_DIM], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ],
    lane: pl.Scalar[pl.INDEX], block: pl.Scalar[pl.INDEX], seq: pl.Scalar[pl.INDEX],
):
    slot = pl.cast(0, pl.INDEX)
    if block > 0:
        slot = (block - 1) % (KV_SLOTS - 1) + 1
    if block >= KV_SLOTS or (block == 0 and seq > 0):
        pl.system.wait_intra_block(pl.cast(KV_EVENT + slot, pl.INT32), pipe=pl.PipeType.MTE3)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    _put = pl.tile.assemble(kv_ring, panel, [slot * KEY_TILE + lane * HEAD_TILE, 0])
    pl.system.set_intra_block(pl.cast(KV_EVENT + slot, pl.INT32), pipe=pl.PipeType.MTE3)


@pl.jit.inline(auto_scope=False)
def _gather_panel(
    cache: pl.Tensor,
    ids: pl.Tile[[INDEX_TOPK + WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    start: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
    contiguous: pl.Scalar[pl.INT32],
    stride: pl.constexpr,
    width: pl.constexpr,
    packed: pl.constexpr,
):
    raw = _gather_rows(cache, ids, start, lane, contiguous,
                       stride if packed else HEAD_DIM, width if packed else HEAD_DIM, packed)
    if packed:
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        panel = _unpack_fp8_panel(raw)
    else:
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 2)
        panel = _pack_nz(pl.tile.reshape(raw, [LANE_WIDTH]))
    return panel


@pl.jit.inline(auto_scope=False)
def _online_softmax(
    scores: pl.Tile[[HEAD_TILE, KEY_TILE], pl.FP32, pl.Mem.Vec],
    ids: pl.Tile[[INDEX_TOPK + WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    start: pl.Scalar[pl.INDEX],
    state: pl.Tile[[STATE_SIZE], pl.FP32, pl.Mem.Vec],
    probabilities: pl.Tile[
        [HEAD_TILE, KEY_TILE], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512),
    ],
    increment: pl.Scalar[pl.INT32], visible: pl.constexpr,
):
    """Keep raw QK maxima, the PV reference, two corrections and eight partial sums per head."""
    dots = pl.tile.reshape(scores, [HEAD_TILE * KEY_TILE])
    peak_words: pl.Tile[[KEY_TILE], pl.FP32, pl.MemRef("D_peak"), pl.Mem.Vec] = pl.tile.create(
        [KEY_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec,
    )
    with pl.reg_scope(auto_sync=False):
        cols = pl.reg.full_mask(lanes=KEY_TILE)
        heads = pl.reg.active_mask(HEAD_TILE, lanes=64)
        floor = pl.reg.broadcast(FP32_LOWEST, lanes=KEY_TILE, dtype=pl.FP32)
        lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        if not visible:
            word = pl.reg.load(ids, start, lanes=KEY_TILE)
            left, right = pl.reg.dintlv(word, word)
            offsets = pl.reg.bitwise_and(lanes, pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32), cols)
        old_alpha = pl.reg.load(state, 2 * HEAD_TILE, lanes=64)
        prev_max = pl.reg.load(state, 0, lanes=64)
        prev_ref = pl.reg.load(state, HEAD_TILE, lanes=64)
        # Each 128-word NZ chunk holds eight heads and 16 adjacent keys.
        # Deinterleaving leaves eight even and eight odd keys per head.
        m0 = floor
        m1 = floor
        m2 = floor
        m3 = floor
        for cg in pl.hardware_loop(4):
            if visible:
                live0 = cols
                live1 = cols
            else:
                lookup = pl.reg.adds(offsets, pl.cast(cg * 8, pl.UINT32), cols)
                live0 = pl.reg.compares(pl.reg.gather_lanes(left, lookup), 0, cols, predicate="ge")
                live1 = pl.reg.compares(pl.reg.gather_lanes(right, lookup), 0, cols, predicate="ge")
            low0 = pl.reg.load(dots, cg * 512 + 0, lanes=64)
            high0 = pl.reg.load(dots, cg * 512 + 64, lanes=64)
            even0, odd0 = pl.reg.dintlv(low0, high0)
            if visible:
                m0 = pl.reg.maximum(m0, even0, cols)
                m0 = pl.reg.maximum(m0, odd0, cols)
            else:
                m0 = pl.reg.maximum(m0, pl.reg.select(live0, even0, floor), cols)
                m0 = pl.reg.maximum(m0, pl.reg.select(live1, odd0, floor), cols)
            low1 = pl.reg.load(dots, cg * 512 + 128, lanes=64)
            high1 = pl.reg.load(dots, cg * 512 + 192, lanes=64)
            even1, odd1 = pl.reg.dintlv(low1, high1)
            if visible:
                m1 = pl.reg.maximum(m1, even1, cols)
                m1 = pl.reg.maximum(m1, odd1, cols)
            else:
                m1 = pl.reg.maximum(m1, pl.reg.select(live0, even1, floor), cols)
                m1 = pl.reg.maximum(m1, pl.reg.select(live1, odd1, floor), cols)
            low2 = pl.reg.load(dots, cg * 512 + 256, lanes=64)
            high2 = pl.reg.load(dots, cg * 512 + 320, lanes=64)
            even2, odd2 = pl.reg.dintlv(low2, high2)
            if visible:
                m2 = pl.reg.maximum(m2, even2, cols)
                m2 = pl.reg.maximum(m2, odd2, cols)
            else:
                m2 = pl.reg.maximum(m2, pl.reg.select(live0, even2, floor), cols)
                m2 = pl.reg.maximum(m2, pl.reg.select(live1, odd2, floor), cols)
            low3 = pl.reg.load(dots, cg * 512 + 384, lanes=64)
            high3 = pl.reg.load(dots, cg * 512 + 448, lanes=64)
            even3, odd3 = pl.reg.dintlv(low3, high3)
            if visible:
                m3 = pl.reg.maximum(m3, even3, cols)
                m3 = pl.reg.maximum(m3, odd3, cols)
            else:
                m3 = pl.reg.maximum(m3, pl.reg.select(live0, even3, floor), cols)
                m3 = pl.reg.maximum(m3, pl.reg.select(live1, odd3, floor), cols)
        _peak0 = pl.reg.store(peak_words, 0, pl.reg.reduce_max(m0, cols, group_size=8))
        _peak1 = pl.reg.store(peak_words, 8, pl.reg.reduce_max(m1, cols, group_size=8))
        _peak2 = pl.reg.store(peak_words, 16, pl.reg.reduce_max(m2, cols, group_size=8))
        _peak3 = pl.reg.store(peak_words, 24, pl.reg.reduce_max(m3, cols, group_size=8))
        pl.reg.mem_bar("VST_VLD")
        idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        peaks = pl.reg.gather(peak_words, idx, heads)
        running = pl.reg.maximum(peaks, prev_max, heads)
        # FlashMLA scales the difference of raw maxima, including at the threshold.
        diff = pl.reg.sub(running, prev_ref, heads)
        delta = pl.reg.reduce_max(pl.reg.muls(diff, SOFTMAX_SCALE, heads), heads)
        increase = pl.reg.broadcast(delta, lanes=64, dtype=pl.FP32)
        rescale = pl.reg.compares(increase, RESCALE_THRESHOLD, heads, predicate="gt")
        reference = pl.reg.select(rescale, running, prev_ref)
        alpha = pl.reg.exp(pl.reg.muls(pl.reg.sub(prev_ref, reference, heads), SOFTMAX_SCALE, heads), heads)
        pl.reg.mem_bar("VLD_VST")
        _maximum = pl.reg.store(state, 0, running, heads)
        _scale = pl.reg.store(state, HEAD_TILE, reference, heads)
        # Scale once per head, preserving the original FP32 multiplication order.
        scaled = pl.reg.muls(reference, SOFTMAX_SCALE, heads)
        _previous = pl.reg.store(state, PREV_ALPHA, old_alpha, heads)
        _alpha = pl.reg.store(state, 2 * HEAD_TILE, alpha, heads)
        one = pl.reg.broadcast(increment, lanes=64, dtype=pl.INT32)
        zero = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
        flag = pl.reg.interpret_cast(pl.reg.select(rescale, one, zero), dtype=pl.FP32)
        _flag = pl.reg.store(state, FLAG_OFFSET, flag, heads)

        # Carry eight FP32 sums per head across the four column groups.
        # Add the even/odd pair first to preserve the native rounding order.
        row_idx = pl.reg.shift_rights(lanes, 3, cols)
        row0 = pl.reg.adds(row_idx, 0, cols)
        scale0 = pl.reg.gather_lanes(scaled, row0)
        corr0 = pl.reg.gather_lanes(alpha, row0)
        sum0 = pl.reg.mul(pl.reg.load(state, SUM_BASE + 0, lanes=64), corr0, cols)
        row1 = pl.reg.adds(row_idx, 8, cols)
        scale1 = pl.reg.gather_lanes(scaled, row1)
        corr1 = pl.reg.gather_lanes(alpha, row1)
        sum1 = pl.reg.mul(pl.reg.load(state, SUM_BASE + 64, lanes=64), corr1, cols)
        row2 = pl.reg.adds(row_idx, 16, cols)
        scale2 = pl.reg.gather_lanes(scaled, row2)
        corr2 = pl.reg.gather_lanes(alpha, row2)
        sum2 = pl.reg.mul(pl.reg.load(state, SUM_BASE + 128, lanes=64), corr2, cols)
        row3 = pl.reg.adds(row_idx, 24, cols)
        scale3 = pl.reg.gather_lanes(scaled, row3)
        corr3 = pl.reg.gather_lanes(alpha, row3)
        sum3 = pl.reg.mul(pl.reg.load(state, SUM_BASE + 192, lanes=64), corr3, cols)
        for cg in pl.hardware_loop(4):
            if visible:
                live0 = cols
                live1 = cols
            else:
                lookup = pl.reg.adds(offsets, pl.cast(cg * 8, pl.UINT32), cols)
                live0 = pl.reg.compares(pl.reg.gather_lanes(left, lookup), 0, cols, predicate="ge")
                live1 = pl.reg.compares(pl.reg.gather_lanes(right, lookup), 0, cols, predicate="ge")
            low0 = pl.reg.load(dots, cg * 512 + 0, lanes=64)
            high0 = pl.reg.load(dots, cg * 512 + 64, lanes=64)
            even0, odd0 = pl.reg.dintlv(low0, high0)
            w0_0 = pl.reg.expdif(pl.reg.muls(even0, SOFTMAX_SCALE, cols), scale0, live0)
            w1_0 = pl.reg.expdif(pl.reg.muls(odd0, SOFTMAX_SCALE, cols), scale0, live1)
            sum0 = pl.reg.add(sum0, pl.reg.add(w0_0, w1_0, cols), cols)
            z0_0, z1_0 = pl.reg.intlv(w0_0, w1_0)
            bf0_0 = pl.reg.convert(z0_0, dtype=pl.BF16, rounding="R", saturate=False)
            bf1_0 = pl.reg.convert(z1_0, dtype=pl.BF16, rounding="R", saturate=False)
            _lo0 = pl.reg.store(probabilities, cg * 512 + 0, bf0_0)
            _hi0 = pl.reg.store(probabilities, cg * 512 + 64, bf1_0)
            low1 = pl.reg.load(dots, cg * 512 + 128, lanes=64)
            high1 = pl.reg.load(dots, cg * 512 + 192, lanes=64)
            even1, odd1 = pl.reg.dintlv(low1, high1)
            w0_1 = pl.reg.expdif(pl.reg.muls(even1, SOFTMAX_SCALE, cols), scale1, live0)
            w1_1 = pl.reg.expdif(pl.reg.muls(odd1, SOFTMAX_SCALE, cols), scale1, live1)
            sum1 = pl.reg.add(sum1, pl.reg.add(w0_1, w1_1, cols), cols)
            z0_1, z1_1 = pl.reg.intlv(w0_1, w1_1)
            bf0_1 = pl.reg.convert(z0_1, dtype=pl.BF16, rounding="R", saturate=False)
            bf1_1 = pl.reg.convert(z1_1, dtype=pl.BF16, rounding="R", saturate=False)
            _lo1 = pl.reg.store(probabilities, cg * 512 + 128, bf0_1)
            _hi1 = pl.reg.store(probabilities, cg * 512 + 192, bf1_1)
            low2 = pl.reg.load(dots, cg * 512 + 256, lanes=64)
            high2 = pl.reg.load(dots, cg * 512 + 320, lanes=64)
            even2, odd2 = pl.reg.dintlv(low2, high2)
            w0_2 = pl.reg.expdif(pl.reg.muls(even2, SOFTMAX_SCALE, cols), scale2, live0)
            w1_2 = pl.reg.expdif(pl.reg.muls(odd2, SOFTMAX_SCALE, cols), scale2, live1)
            sum2 = pl.reg.add(sum2, pl.reg.add(w0_2, w1_2, cols), cols)
            z0_2, z1_2 = pl.reg.intlv(w0_2, w1_2)
            bf0_2 = pl.reg.convert(z0_2, dtype=pl.BF16, rounding="R", saturate=False)
            bf1_2 = pl.reg.convert(z1_2, dtype=pl.BF16, rounding="R", saturate=False)
            _lo2 = pl.reg.store(probabilities, cg * 512 + 256, bf0_2)
            _hi2 = pl.reg.store(probabilities, cg * 512 + 320, bf1_2)
            low3 = pl.reg.load(dots, cg * 512 + 384, lanes=64)
            high3 = pl.reg.load(dots, cg * 512 + 448, lanes=64)
            even3, odd3 = pl.reg.dintlv(low3, high3)
            w0_3 = pl.reg.expdif(pl.reg.muls(even3, SOFTMAX_SCALE, cols), scale3, live0)
            w1_3 = pl.reg.expdif(pl.reg.muls(odd3, SOFTMAX_SCALE, cols), scale3, live1)
            sum3 = pl.reg.add(sum3, pl.reg.add(w0_3, w1_3, cols), cols)
            z0_3, z1_3 = pl.reg.intlv(w0_3, w1_3)
            bf0_3 = pl.reg.convert(z0_3, dtype=pl.BF16, rounding="R", saturate=False)
            bf1_3 = pl.reg.convert(z1_3, dtype=pl.BF16, rounding="R", saturate=False)
            _lo3 = pl.reg.store(probabilities, cg * 512 + 384, bf0_3)
            _hi3 = pl.reg.store(probabilities, cg * 512 + 448, bf1_3)
        pl.reg.mem_bar("VLD_VST")
        _sum0 = pl.reg.store(state, SUM_BASE + 0, sum0)
        _sum1 = pl.reg.store(state, SUM_BASE + 64, sum1)
        _sum2 = pl.reg.store(state, SUM_BASE + 128, sum2)
        _sum3 = pl.reg.store(state, SUM_BASE + 192, sum3)


@pl.jit.inline(auto_scope=False)
def _accumulate_pv(
    pv_box: pl.Tile[[HEAD_TILE, HEAD_DIM], pl.FP32, pl.Mem.Vec],
    acc: pl.Tile[[LANE_WIDTH], pl.FP32, pl.Mem.Vec],
    state: pl.Tile[[STATE_SIZE], pl.FP32, pl.Mem.Vec],
    alpha_base: pl.constexpr,
):
    pl.system.wait_intra_block(PV_EVENT, pipe=pl.PipeType.V)
    pl.tile.mark_remote_written(pv_box)
    partial = pl.tile.reshape(pv_box, [LANE_WIDTH])
    with pl.reg_scope(auto_sync=False):
        mask = pl.reg.full_mask(lanes=64)
        for head in pl.hardware_loop(HEAD_TILE):
            alpha = pl.reg.load(state, alpha_base + head, lanes=1)
            factor = pl.reg.broadcast(alpha, lanes=64, dtype=pl.FP32)
            for col in pl.hardware_loop(HEAD_DIM // 64):
                offset = head * HEAD_DIM + col * 64
                prior = pl.reg.load(acc, offset, lanes=64)
                current = pl.reg.load(partial, offset, lanes=64)
                merged = pl.reg.add(prior, current, mask)
                update = pl.reg.mul(merged, factor, mask)
                _acc = pl.reg.store(acc, offset, update)
    pl.system.set_intra_block(PV_EVENT, pipe=pl.PipeType.V)


@pl.jit.inline(auto_scope=False)
def _consume_flush(
    pv_box: pl.Tile[[HEAD_TILE, HEAD_DIM], pl.FP32, pl.Mem.Vec],
    acc: pl.Tile[[LANE_WIDTH], pl.FP32, pl.Mem.Vec],
    state: pl.Tile[[STATE_SIZE], pl.FP32, pl.Mem.Vec],
    flags: pl.Tensor, worker: pl.Scalar[pl.INDEX], block: pl.Scalar[pl.INDEX],
    flushed: pl.Scalar[pl.INT32], stamp: pl.Scalar[pl.INT32],
    alpha_base: pl.constexpr,
):
    pl.system.wait_intra_block(RESCALE_EVENT, pipe=pl.PipeType.S)
    reset = _needs_flush(flags, stamp, worker, block)
    if reset > 0:
        pl.system.barrier(pipe=pl.PipeType.V)
        if flushed == 0:
            with pl.reg_scope():
                zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
                for chunk in pl.hardware_loop(LANE_WIDTH // 64):
                    _init = pl.reg.store(acc, chunk * 64, zero)
        pl.system.barrier(pipe=pl.PipeType.V)
        _accumulate_pv(pv_box, acc, state, alpha_base)
    if reset > 0:
        pl.system.barrier(pipe=pl.PipeType.V)
    return reset


@pl.jit.inline(auto_scope=False)
def _normalize(
    state: pl.Tile[[STATE_SIZE], pl.FP32, pl.Mem.Vec],
    sinks: pl.Tile[[HEAD_TILE], pl.FP32, pl.Mem.Vec],
):
    """Use the released flag space for the denominator. Tail rescaling still needs alpha."""
    with pl.reg_scope():
        heads = pl.reg.active_mask(HEAD_TILE, lanes=64)
        for i in pl.hardware_loop(HEAD_TILE // 8):
            sums = pl.reg.load(state, SUM_BASE + i * 64, lanes=64)
            denom8 = pl.reg.reduce_sum(sums, pl.reg.full_mask(lanes=64), reassoc=True, group_size=SUM_LANES)
            _denom = pl.reg.store(state, FLAG_OFFSET + i * 8, denom8)
        peak = pl.reg.load(state, 0, lanes=64)
        live = pl.reg.compares(peak, FP32_LOWEST, heads, predicate="gt")
        ref = pl.reg.load(state, HEAD_TILE, lanes=64)
        denom = pl.reg.load(state, FLAG_OFFSET, lanes=64)
        idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        sink = pl.reg.gather(sinks, idx, heads)
        mass = pl.reg.expdif(sink, pl.reg.muls(ref, SOFTMAX_SCALE, heads), live)
        total = pl.reg.add(denom, mass, heads)
        ones = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        _normalizer = pl.reg.store(state, 0, pl.reg.div(ones, total, live), heads)
    return state


@pl.jit.inline(auto_scope=False)
def _finish_mla(
    acc: pl.Tile[[LANE_WIDTH], pl.FP32, pl.Mem.Vec],
    state: pl.Tile[[STATE_SIZE], pl.FP32, pl.Mem.Vec],
    cosine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
    retired: pl.Tile[[LANE_WIDTH], pl.FP32, pl.Mem.Vec],
):
    """Quantize the inverse-rotated FP32 result."""
    # The partial accumulator has already been merged. Keep quantization out of
    # the UB storage still being read by the next query and window transfers.
    workspace = pl.tile.reshape(retired, [1, LANE_WIDTH])
    raw_data = pl.tile.slice(workspace, [1, LANE_WIDTH // 4], [0, 0])
    payload = pl.tile.reinterpret_view(raw_data, pl.INT8, shape=[LANE_WIDTH])
    maxima = pl.tile.reshape(pl.tile.slice(workspace, [1, LANE_WIDTH // 16], [0, LANE_WIDTH // 4]), [LANE_WIDTH // 16])
    factors = pl.tile.reshape(pl.tile.slice(workspace, [1, LANE_WIDTH // 16], [0, 5 * LANE_WIDTH // 16]), [LANE_WIDTH // 16])
    raw_codes = pl.tile.slice(workspace, [1, LANE_WIDTH // (4 * MX_GROUP)], [0, 6 * LANE_WIDTH // 16])
    codes = pl.tile.reinterpret_view(raw_codes, pl.UINT8, shape=[LANE_WIDTH // MX_GROUP])
    with pl.reg_scope(auto_sync=False):
        mask = pl.reg.full_mask(lanes=64)
        half = pl.reg.active_mask(32, lanes=64)
        idx = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        c = pl.reg.gather(cosine, idx, half)
        s = pl.reg.gather(sine, idx, half)
        # Two coefficient vectors encode the real and imaginary dot products.
        rope_a, _unused_a = pl.reg.intlv(c, s)
        rope_b, _unused_b = pl.reg.intlv(pl.reg.neg(s, mask), c)
        low_bit = pl.reg.bitwise_and(idx, pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32), mask)
        perm = pl.reg.add(pl.reg.shift_rights(idx, 1, mask), pl.reg.shift_lefts(low_bit, 5, mask), mask)
        for row in pl.hardware_loop(HEAD_TILE):
            for frag in pl.unroll(HEAD_DIM // 128 - 1):
                offset = row * HEAD_DIM + frag * 128
                lo = pl.reg.load(acc, offset, lanes=64)
                hi = pl.reg.load(acc, offset + 64, lanes=64)
                even, odd = pl.reg.dintlv(lo, hi)
                pair_max = pl.reg.maximum(pl.reg.abs(even, mask), pl.reg.abs(odd, mask), mask)
                max16 = pl.reg.reduce_max(pair_max, mask, group_size=8)
                _max = pl.reg.store(maxima, (frag * HEAD_TILE + row) * 8, max16)

            offset = row * HEAD_DIM + HEAD_DIM - 128
            lo = pl.reg.load(acc, offset, lanes=64)
            src = pl.reg.load(acc, offset + 64, lanes=64)
            # Lane pairs in the concatenated products belong to one output component.
            real_terms = pl.reg.mul(src, rope_a, mask)
            imag_terms = pl.reg.mul(src, rope_b, mask)
            first, second = pl.reg.dintlv(real_terms, imag_terms)
            pair_sums = pl.reg.add(first, second, mask)
            rot = pl.reg.gather_lanes(pair_sums, perm)
            _last = pl.reg.store(acc, offset + 64, rot)
            even, odd = pl.reg.dintlv(lo, rot)
            pair_max = pl.reg.maximum(pl.reg.abs(even, mask), pl.reg.abs(odd, mask), mask)
            max16 = pl.reg.reduce_max(pair_max, mask, group_size=8)
            _last_max = pl.reg.store(maxima, (3 * HEAD_TILE + row) * 8, max16)

        # Combine adjacent 16-element maxima and compute 64 scale codes at a time.
        pl.reg.mem_bar("VST_VLD")
        normalizers = pl.reg.load(state, 0, lanes=64)
        lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        heads_lo = pl.reg.shift_rights(lanes, 2, mask)
        for frag in pl.hardware_loop(HEAD_DIM // 128):
            for half in pl.unroll(2):
                sf = frag * HEAD_TILE * 4 + half * 64
                a = pl.reg.load(maxima, sf * 2, lanes=64)
                b = pl.reg.load(maxima, sf * 2 + 64, lanes=64)
                even_max, odd_max = pl.reg.dintlv(a, b)
                amax = pl.reg.maximum(even_max, odd_max, mask)
                head_ids = pl.reg.adds(heads_lo, pl.cast(half * 16, pl.UINT32), mask)
                denorm = pl.reg.gather_lanes(normalizers, head_ids)
                scaled = pl.reg.mul(amax, denorm, mask)
                ratio = pl.reg.muls(pl.reg.maximums(scaled, 1e-4, mask), 1.0 / 448.0, mask)
                bits = pl.reg.interpret_cast(ratio, dtype=pl.INT32)
                exponent = pl.reg.adds(pl.reg.shift_rights(pl.reg.adds(bits, -1, mask), 23, mask), 1, mask)
                _codes = pl.reg.store(codes, sf, pl.reg.convert(exponent, dtype=pl.UINT8, saturate=False))
                inv = pl.reg.sub(pl.reg.broadcast(254, lanes=64, dtype=pl.INT32), exponent, mask)
                power = pl.reg.interpret_cast(pl.reg.shift_lefts(inv, 23, mask), dtype=pl.FP32)
                multiplier = pl.reg.mul(power, denorm, mask)
                lo2, hi2 = pl.reg.intlv(multiplier, multiplier)
                _m0 = pl.reg.store(factors, sf * 2, lo2)
                _m1 = pl.reg.store(factors, sf * 2 + 64, hi2)

        pl.reg.mem_bar("VST_VLD")
        for row in pl.hardware_loop(HEAD_TILE):
            for frag in pl.unroll(HEAD_DIM // 128):
                offset = row * HEAD_DIM + frag * 128
                lo = pl.reg.load(acc, offset, lanes=64)
                hi = pl.reg.load(acc, offset + 64, lanes=64)
                start = (frag * HEAD_TILE + row) * 8
                coef = pl.reg.group_broadcast(pl.reg.load(factors, start, lanes=8), lanes=64)
                c0, c1 = pl.reg.intlv(coef, coef)
                q0 = pl.reg.mul(lo, c0, mask)
                q1 = pl.reg.mul(hi, c1, mask)
                f0 = pl.reg.convert(q0, dtype=pl.FP8E4M3FN, rounding="R", saturate=True)
                f1 = pl.reg.convert(q1, dtype=pl.FP8E4M3FN, rounding="R", saturate=True)
                _lo = pl.reg.store(payload, offset, pl.reg.interpret_cast(f0, dtype=pl.INT8))
                _hi = pl.reg.store(payload, offset + 64, pl.reg.interpret_cast(f1, dtype=pl.INT8))
    data = pl.tile.reinterpret_view(payload, pl.FP8E4M3FN, shape=[1, LANE_WIDTH])
    pairs = pl.tile.reinterpret_view(codes, pl.INT16, shape=[4, HEAD_TILE * 2])
    return data, pairs


@pl.jit.inline(auto_scope=False)
def _load_query(
    angle_mem: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec],
    idx_mem: pl.Tile[[INDEX_TOPK + WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    q: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, rope_positions: pl.Tensor,
    indices: pl.Tensor, ci: pl.Tensor, token: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX], keys: pl.Scalar[pl.INDEX], packed: pl.constexpr,
):
    """Issue the index, RoPE and query reads together."""
    window = pl.tensor.dim(indices, 1)
    rows = pl.tile.reshape(idx_mem, [1, INDEX_TOPK + WINDOW_KEYS])
    rows = pl.tile.gather_row(rows, indices, [0, 0], [token, 0], [1, INDEX_TOPK + WINDOW_KEYS],
                              valid_shape=[1, window])
    if packed:
        if keys > window:
            rows = pl.tile.gather_row(rows, ci, [0, WINDOW_KEYS], [token, 0], [1, INDEX_TOPK],
                                      valid_shape=[1, keys - window])
    position = pl.tensor.read(rope_positions, [token], cache=pl.CachePolicy.DCACHE_BYPASS)
    row = pl.cast(pl.max(position, 0), pl.INDEX)
    if packed:
        _trig = pl.tile.gather_row(angle_mem, cos, [0, 0], [row, 0], [1, 64])
    else:
        _c = pl.tile.gather_row(angle_mem, cos, [0, 0], [row, 0], [1, 32])
        _s = pl.tile.gather_row(angle_mem, sin, [0, 32], [row, 0], [1, 32])
    c = pl.tile.slice(angle_mem, [1, 32], [0, 0])
    s = pl.tile.slice(angle_mem, [1, 32], [0, 32])
    cosine = pl.tile.reshape(c, [32])
    sine = pl.tile.reshape(s, [32])
    qrows = pl.tensor.view(q, [pl.tensor.dim(q, 0) * LOCAL_H, HEAD_DIM])
    query = pl.load(qrows, [token * LOCAL_H + lane * HEAD_TILE, HEAD_DIM - 64], [HEAD_TILE, 64],
                    target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
    return rows, cosine, sine, query


@pl.jit.inline(auto_scope=False)
def _post_first_kv(
    kv_ring: pl.Tile[[KV_SLOTS * KEY_TILE, HEAD_DIM], pl.BF16, pl.Mem.Mat],
    kv: pl.Tensor, ids: pl.Tile[[INDEX_TOPK + WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    bases: pl.Tile[[BASE_WORDS], pl.INT32, pl.Mem.Vec],
    lane: pl.Scalar[pl.INDEX], seq: pl.Scalar[pl.INDEX], direct_window: pl.Scalar[pl.INDEX], packed: pl.constexpr,
):
    if direct_window > 0:
        if seq > 0:
            # Consume the preceding query's credit. Only fallback panels signal readiness.
            pl.system.wait_intra_block(KV_EVENT, pipe=pl.PipeType.MTE3)
    else:
        # Release the preceding query and wait for scalar reads of the base table.
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 6)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 6)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 6)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 6)
        first_base = pl.tile.read(bases, [0])
        initial = _gather_panel(kv, ids, 0, lane, first_base, HEAD_DIM, HEAD_DIM, packed)
        _post_kv(kv_ring, initial, lane, pl.cast(0, pl.INDEX), seq)


@pl.jit.inline(auto_scope=False)
def _first_window_slot(pending: pl.Tile[[3 * HEAD_TILE, COMPRESSED_CACHE_BYTES], pl.UINT8, pl.Mem.Vec]):
    """Alias KV0 with the first two released FP4 slots. KV1 stays separate."""
    pl.static_assert(CACHE_ROW_TILE <= 2 * COMPRESSED_CACHE_BYTES, "Two FP4 slots must hold one window")
    space = pl.tile.reshape(pending, [1, 3 * HEAD_TILE * COMPRESSED_CACHE_BYTES])
    head = pl.tile.slice(space, [1, HEAD_TILE * CACHE_ROW_TILE], [0, 0])
    return pl.tile.reshape(head, [HEAD_TILE, CACHE_ROW_TILE])


@pl.jit.inline(auto_scope=False)
def _fetch_first_window(
    raw: pl.Tile[[HEAD_TILE, CACHE_ROW_TILE], pl.UINT8, pl.Mem.Vec],
    kv: pl.Tensor, ids: pl.Tile[[INDEX_TOPK + WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    bases: pl.Tile[[BASE_WORDS], pl.INT32, pl.Mem.Vec],
    lane: pl.Scalar[pl.INDEX], event: pl.constexpr, packed: pl.constexpr,
):
    """Read the classified window base, then start KV0 without waiting for KV1."""
    if packed:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, event)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, event)
        first_base = pl.tile.read(bases, [0])
        _initial = _gather_into(
            raw, kv, ids, pl.cast(0, pl.INDEX), lane, first_base, pl.cast(0, pl.INDEX),
            CACHE_ROW_TILE, WINDOW_CACHE_BYTES, HEAD_TILE, pl.UINT8 if packed else pl.BF16, packed,
        )
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)


@pl.jit.inline(auto_scope=False)
def _publish_query(
    pending: pl.Tile[[3 * HEAD_TILE, COMPRESSED_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    base_mem: pl.Tile[[BASE_WORDS], pl.INT32, pl.Mem.Vec],
    query_ring: pl.Tile[[LOCAL_H, 2 * HEAD_DIM], pl.BF16, pl.Mem.Mat], seq: pl.Scalar[pl.INDEX],
    rows: pl.Tile[[1, INDEX_TOPK + WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    cosine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[32], pl.FP32, pl.Mem.Vec],
    query: pl.Tile[[HEAD_TILE, 64], pl.BF16, pl.Mem.Vec],
    kv: pl.Tensor, indices: pl.Tensor, extra: pl.Tensor,
    lane: pl.Scalar[pl.INDEX], keys: pl.Scalar[pl.INDEX], packed: pl.constexpr,
):
    """Publish the rotated query and both decode window panels."""
    window = pl.tensor.dim(indices, 1)
    ids = pl.tile.reshape(rows, [INDEX_TOPK + WINDOW_KEYS])
    bases = base_mem
    if not packed:
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
    # With only two panels, the second window is live until the last softmax.
    elif keys <= WINDOW_KEYS or seq == 0:
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
        # For SWA the next window is staged in the unused compressed-index region.
        src_window = pl.min(seq, 1) * WINDOW_KEYS
        ids, bases = _sort_indices(ids, bases, 0, window, pl.tensor.dim(kv, 0), lane, src_window)
    # Decode shares one vector function between the window and the rotary tail.
    if packed:
        first_raw = _first_window_slot(pending)
        if keys <= WINDOW_KEYS or seq == 0:
            _fetch_first_window(first_raw, kv, ids, bases, lane, 0, packed)
        base = pl.tile.read(bases, [1])
        raw_window = _gather_rows(kv, ids, KEY_TILE, lane, base, CACHE_ROW_TILE, WINDOW_CACHE_BYTES, packed)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 3)
        if keys > WINDOW_KEYS and seq > 0:
            # Window indices are already classified. CI only feeds the FP4 prefetch.
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
        if keys > window:
            ids, bases = _sort_indices(ids, bases, window, keys - window, pl.tensor.dim(extra, 0), lane, window)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
        initial, query_nz = _rotate_and_unpack(first_raw, pl.tile.reshape(query, [HEAD_TILE * 64]), cosine, sine)
        if keys > WINDOW_KEYS:
            # KV0 is consumed. Slots 0 and 1 may now receive KV2 and KV3.
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.tpush_to_aic(initial, split=1, id=1)
    else:
        query_nz = _pack_query(pl.tile.reshape(query, [HEAD_TILE * 64]), cosine, sine)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    slot = seq & 1
    if seq >= 2:
        pl.system.wait_intra_block(pl.cast(QUERY_FREE + slot, pl.INT32), pipe=pl.PipeType.MTE3)
    if slot == 0:
        _tail0 = pl.tile.assemble(query_ring, query_nz, [lane * HEAD_TILE, HEAD_DIM - 64])
    else:
        _tail1 = pl.tile.assemble(query_ring, query_nz, [lane * HEAD_TILE, 2 * HEAD_DIM - 64])
    pl.system.set_intra_block(pl.cast(QUERY_READY + slot, pl.INT32), pipe=pl.PipeType.MTE3)
    if not packed:
        # Start QK on a dense window while the vector core classifies the remaining panels.
        _ordered, _bases = _sort_indices(ids, bases, 0, window, pl.tensor.dim(kv, 0), lane, 0)
    if packed:
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        if keys > WINDOW_KEYS:
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
            for prime in pl.range(2):
                read_base = pl.tile.read(bases, [prime + 2])
                _seed = _gather_into(pending, extra, ids, (prime + 2) * KEY_TILE, lane, read_base, prime * HEAD_TILE,
                                     COMPRESSED_CACHE_BYTES, COMPRESSED_CACHE_BYTES, 3 * HEAD_TILE, pl.UINT8 if packed else pl.BF16, packed)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, prime)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 3)
        window_panel = _unpack_fp8_panel(raw_window)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.tpush_to_aic(window_panel, split=1, id=1)


@pl.jit.inline(auto_scope=False)
def _prime_kv(
    pending: pl.Tile[[3 * HEAD_TILE, COMPRESSED_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    angle_mem: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec],
    idx_mem: pl.Tile[[INDEX_TOPK + WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    base_mem: pl.Tile[[BASE_WORDS], pl.INT32, pl.Mem.Vec],
    query_ring: pl.Tile[[LOCAL_H, 2 * HEAD_DIM], pl.BF16, pl.Mem.Mat], seq: pl.Scalar[pl.INDEX],
    q: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, rope_positions: pl.Tensor,
    kv: pl.Tensor, indices: pl.Tensor, extra: pl.Tensor, ci: pl.Tensor, token: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX], keys: pl.Scalar[pl.INDEX], packed: pl.constexpr,
):
    """Fetch indices and query data together before publishing the rotated query."""
    rows, cosine, sine, query = _load_query(angle_mem, idx_mem, q, cos, sin, rope_positions, indices, ci, token, lane, keys, packed)
    _publish_query(pending, base_mem, query_ring, seq, rows, cosine, sine, query, kv, indices, extra, lane, keys, packed)
    # Protect the first reuse of the published query and KV tiles. Later
    # iterations retire these transfers with the preceding row's payload store.
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 7)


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
    bounds: pl.Tensor,
    flags: pl.InOut[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    keys: pl.Scalar[pl.INDEX],
    packed: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    query_buf: pl.Ptr = pl.system.import_peer_buffer(name="query", peer_func="_mla_cube")
    if packed:
        kv_pipe = pl.system.import_peer_buffer(name="kv", peer_func="_mla_cube")
    else:
        kv_buf: pl.Ptr = pl.system.import_peer_buffer(name="kv", peer_func="_mla_cube")
    prob_buf = pl.system.import_peer_buffer(name="prob", peer_func="_mla_cube")
    # The AIC addresses these same two buffers. Interpret the raw score
    # words as four groups of 16 columns, without an NZ-to-ND copy.
    scores: pl.Tile[
        [HEAD_TILE, KEY_TILE], pl.FP32, pl.MemRef("A_Scores"), pl.Mem.Vec,
    ] = pl.tile.create([HEAD_TILE, KEY_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    pv_box: pl.Tile[
        [HEAD_TILE, HEAD_DIM], pl.FP32, pl.MemRef("B_Values"), pl.Mem.Vec,
    ] = pl.tile.create([HEAD_TILE, HEAD_DIM], pl.FP32, target_memory=pl.Mem.Vec)
    query_ring = pl.tile.from_buffer(query_buf, [LOCAL_H, 2 * HEAD_DIM], pl.BF16)
    if not packed:
        kv_ring = pl.tile.from_buffer(kv_buf, [KV_SLOTS * KEY_TILE, HEAD_DIM], pl.BF16)
    if packed:
        pl.system.aiv_initialize_pipe(v2c_consumer_buf=kv_pipe, dir_mask=2, slot_size=KV_BYTES, slot_num=KV_SLOTS, id=1)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=prob_buf, dir_mask=2, slot_size=PROB_BYTES, slot_num=1, id=2)
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    pl.system.set_intra_block(QK_EVENT, pipe=pl.PipeType.V)
    pl.system.set_intra_block(PV_EVENT, pipe=pl.PipeType.V)
    sinks = pl.load(sink, [lane * HEAD_TILE], [HEAD_TILE], target_memory=pl.Mem.Vec)
    first, last, step = _query_range(active, packed)
    # Both the prologue and the lookahead write these same three allocations.
    # Rebinding the tiles across the loop makes the compiler copy them at each join.
    ids = pl.tile.create([INDEX_TOPK + WINDOW_KEYS], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    bases = pl.tile.create([BASE_WORDS], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    trig = pl.tile.create([1, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    next_window = pl.cast(0, pl.INDEX)
    next_end = pl.cast(0, pl.INDEX)
    next_count = keys
    # Decode owns three 9 KiB raw FP4 slots across queries. MTE2 fills two
    # during the preceding output and the third after the first P is posted.
    pending = pl.tile.create([3 * HEAD_TILE, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    if first < last:
        if not packed:
            next_count, next_end, _first_row, next_window = _panel_plan(bounds, first, keys, packed)
        _prime_kv(
            pending, trig, ids, bases, query_ring, pl.cast(0, pl.INDEX), q, cos, sin, rope_positions, kv, indices, extra, ci, first, lane, keys, packed,
        )
        if not packed:
            _post_first_kv(kv_ring, kv, ids, bases, lane, pl.cast(0, pl.INDEX), next_window, packed)
    for token in pl.range(first, last, step):
        if not packed:
            # Decode already waits for the sort before starting its KV transfers.
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 7)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 7)
        count = next_count
        direct_window = next_window
        direct_end = next_end
        if not packed:
            # Refill the even and odd slots independently. The first two window panels may
            # already be in L1, while later nonconsecutive draws still need the AIV.
            raw1 = _new_raw(HEAD_DIM, packed)
            if KEY_TILE < count and direct_window == 0:
                second = pl.tile.read(bases, [1])
                raw1 = _gather_into(raw1, kv, ids, KEY_TILE, lane, second, pl.cast(0, pl.INDEX),
                                    HEAD_DIM, HEAD_DIM, HEAD_TILE, pl.UINT8 if packed else pl.BF16, packed)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
            raw0 = _new_raw(HEAD_DIM, packed)
            if 2 * KEY_TILE < count and 2 * KEY_TILE >= direct_end:
                third = pl.tile.read(bases, [2])
                raw0 = _gather_into(raw0, kv, ids, 2 * KEY_TILE, lane, third, pl.cast(0, pl.INDEX),
                                    HEAD_DIM, HEAD_DIM, HEAD_TILE, pl.UINT8 if packed else pl.BF16, packed)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        trig_words = pl.tile.reshape(trig, [64])
        state = pl.tile.create([STATE_SIZE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        acc = pl.tile.create([LANE_WIDTH], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            floor = pl.reg.broadcast(FP32_LOWEST, lanes=64, dtype=pl.FP32)
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            _max = pl.reg.store(state, 0, floor)
            _initial = pl.reg.store(state, 2 * HEAD_TILE, zero)
            offsets = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            # Save the current inverse rotation before MTE2 fetches the next query.
            angular = pl.reg.gather(trig_words, offsets, pl.reg.full_mask(lanes=64))
            _trig = pl.reg.store(state, ANGLE_BASE, angular)
            for group in pl.hardware_loop(HEAD_TILE * SUM_LANES // 64):
                _denom = pl.reg.store(state, SUM_BASE + group * 64, zero)

        flushed = pl.cast(0, pl.INT32)
        epoch = (token - first) // step
        shift = (epoch & 7) * 2
        stamp = pl.cast(3 << shift, pl.INT32)
        increment = pl.cast(1 << shift, pl.INT32)
        control_row = worker * 2 + ((epoch >> 3) & 1)
        if lane == 0 and (epoch & 7) == 0:
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            # Reuse the zeroed denominator before softmax updates it. AIV0
            # clears eight queries at a time, before QK0 is acknowledged.
            # Alternate banks so the peer can still read the previous tail.
            clear_words = pl.tile.reinterpret_view(state, pl.INT32, shape=[1, STATE_SIZE])
            init = pl.tile.slice(clear_words, [1, PANEL_COUNT * 8], [0, SUM_BASE])
            pl.store(init, [control_row, 0], flags)
            # Complete the GM write before the scalar handoff to the peer.
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 6)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 6)
        if packed:
            next_tail = pl.tile.create([HEAD_TILE, 64], pl.BF16, target_memory=pl.Mem.Vec)
        # Save the previous alpha so the peer-flag wait can overlap the current softmax.
        for k in pl.range(0, count, KEY_TILE):
            if k + KEY_TILE < count:
                if packed:
                    if k + 2 * KEY_TILE < count:
                        idx = k // KEY_TILE + 2
                        pos = (idx - 2) % 3
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, pos)
                        unpacked = _unpack_fp4_panel(pending, pos * HEAD_TILE * COMPRESSED_CACHE_BYTES)
                        if (idx + 3) * KEY_TILE < count:
                            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, pos)
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                        pl.system.tpush_to_aic(unpacked, split=1, id=1)
                        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
                else:
                    # Publish the next sparse panel before softmax. Keep each padded tile
                    # in its branch so the compiler does not copy it at the join.
                    if (k == 0 and direct_window == 0) or (k > 0 and k + KEY_TILE >= direct_end):
                        if (k // KEY_TILE) & 1 == 1:
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
                            nz0 = _pack_nz(pl.tile.reshape(raw0, [LANE_WIDTH]))
                            _post_kv(kv_ring, nz0, lane, k // KEY_TILE + 1, pl.cast(0, pl.INDEX))
                            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
                        else:
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
                            nz1 = _pack_nz(pl.tile.reshape(raw1, [LANE_WIDTH]))
                            _post_kv(kv_ring, nz1, lane, k // KEY_TILE + 1, pl.cast(0, pl.INDEX))
                            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            if not packed:
                # The slot for KV[j+1] is free. Refill it with KV[j+3] while KV[j+2] stays live.
                if k + 3 * KEY_TILE < count and k + 3 * KEY_TILE >= direct_end:
                    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
                    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
                    next_base = pl.tile.read(bases, [k // KEY_TILE + 3])
                    if (k // KEY_TILE) & 1 == 1:
                        raw0 = _gather_into(raw0, kv, ids, k + 3 * KEY_TILE, lane, next_base, pl.cast(0, pl.INDEX),
                                            HEAD_DIM, HEAD_DIM, HEAD_TILE, pl.UINT8 if packed else pl.BF16, packed)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
                    else:
                        raw1 = _gather_into(raw1, kv, ids, k + 3 * KEY_TILE, lane, next_base, pl.cast(0, pl.INDEX),
                                            HEAD_DIM, HEAD_DIM, HEAD_TILE, pl.UINT8 if packed else pl.BF16, packed)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
                if k + KEY_TILE < count and ((k == 0 and direct_window == 0) or (k > 0 and k + KEY_TILE >= direct_end)):
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            if packed:
                if k > 0:
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
            # Decode keeps P private so its previous MTE3 read can overlap
            # unpacking. Prefill shares NZ storage with P and waits before reuse.
            pl.system.wait_intra_block(QK_EVENT, pipe=pl.PipeType.V)
            pl.tile.mark_remote_written(scores)
            if packed:
                probabilities: pl.Tile[
                    [HEAD_TILE, KEY_TILE], pl.BF16, pl.MemRef("C_Prob"), pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512),
                ] = pl.tile.create([HEAD_TILE, KEY_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            else:
                probabilities: pl.Tile[
                    [HEAD_TILE, KEY_TILE], pl.BF16, pl.Mem.Vec,
                    pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                                fractal=512),
                ] = pl.tile.create([HEAD_TILE, KEY_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            if pl.tile.read(bases, [PANEL_COUNT + k // KEY_TILE]) >= 0:
                _online_softmax(scores, ids, k, state, probabilities, increment, True)
            else:
                _online_softmax(scores, ids, k, state, probabilities, increment, False)
            pl.system.set_intra_block(QK_EVENT, pipe=pl.PipeType.V)
            if k > 0:
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 0)
            # Publish P[k] before reading the previous rescale decision.
            # The AIC frees P[k-1] before it can block on a partial PV.
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            if packed:
                if k + 2 * KEY_TILE < count:
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.tpush_to_aic(probabilities, split=1, id=2)
            if packed:
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
            else:
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            if packed:
                if k + 2 * KEY_TILE == count and token + step < last:
                    # The current angle table is already saved in state. MTE2 can
                    # fetch the next rotary tail while the AIC consumes this P tile.
                    future = token + step
                    pos_next = pl.tensor.read(rope_positions, [future], cache=pl.CachePolicy.DCACHE_BYPASS)
                    angle_next = pl.cast(pl.max(pos_next, 0), pl.INDEX)
                    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 3)
                    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 3)
                    _ftrig = pl.tile.gather_row(trig, cos, [0, 0], [angle_next, 0], [1, 64])
                    qrows = pl.tensor.view(q, [pl.tensor.dim(q, 0) * LOCAL_H, HEAD_DIM])
                    _qt = pl.tile.gather_row(next_tail, qrows, [0, 0], [future * LOCAL_H + lane * HEAD_TILE, HEAD_DIM - 64],
                                             [HEAD_TILE, 64], cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                    table = pl.tile.reshape(ids, [1, INDEX_TOPK + WINDOW_KEYS])
                    if count > WINDOW_KEYS:
                        # The two window panels are retired. Only compressed indices remain live.
                        _fw = pl.tile.gather_row(table, indices, [0, 0], [future, 0], [1, WINDOW_KEYS])
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 6)
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 6)
                        _sorted, _first_bases = _sort_indices(ids, bases, 0, pl.cast(WINDOW_KEYS, pl.INDEX), pl.tensor.dim(kv, 0), lane, 0)
                        # The last FP4 panel has been consumed. The earlier V->MTE2
                        # event protects its slots. Event 0 still belongs to this softmax.
                        future_raw = _first_window_slot(pending)
                        _fetch_first_window(future_raw, kv, ids, bases, lane, 3, packed)
                    else:
                        # Keep k=1 live until the current row's final softmax consumes it.
                        _ahead = pl.tile.gather_row(table, indices, [0, WINDOW_KEYS], [future, 0], [1, WINDOW_KEYS])
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
            if k > KEY_TILE:
                reset = _consume_flush(pv_box, acc, state, flags, control_row, k // KEY_TILE - 1, flushed, stamp, PREV_ALPHA)
                flushed = flushed + reset
            if packed:
                if k + 4 * KEY_TILE < count:
                    idx = k // KEY_TILE + 2
                    nxt = idx % 3
                    if idx >= 3:
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, nxt)
                    next_base = pl.tile.read(bases, [idx + 2])
                    _advance = _gather_into(pending, extra, ids, (idx + 2) * KEY_TILE, lane, next_base, nxt * HEAD_TILE,
                                            COMPRESSED_CACHE_BYTES, COMPRESSED_CACHE_BYTES, 3 * HEAD_TILE, pl.UINT8 if packed else pl.BF16, packed)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, nxt)
            if k > 0:
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 0)
                bits = pl.tile.reinterpret_view(state, pl.INT32)
                trigger = pl.tile.read(bits, [FLAG_OFFSET])
                if trigger > 0:
                    # Two bits hold 0, 1 or 2. Never carry between queries.
                    bump = pl.tile.reshape(bits, [1, STATE_SIZE])
                    update = pl.tile.slice(bump, [1, 8], [0, FLAG_OFFSET])
                    pl.store(update, [control_row, k // KEY_TILE * 8], flags, atomic=pl.AtomicType.Add)
                    # Complete the GM write before the scalar handoff to the peer.
                    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 6)
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 6)
                pl.system.set_intra_block(RESCALE_EVENT, pipe=pl.PipeType.S)

            if not packed:
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        if packed:
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
        # Overlap the next query with the tail PV. Its flags are written only after
        # the current output is consumed, even when the last panel forces a flush.
        if packed:
            state = _normalize(state, sinks)
            if token + step < last:
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
                table = pl.tile.reshape(ids, [1, INDEX_TOPK + WINDOW_KEYS])
                if count > WINDOW_KEYS:
                    _fc = pl.tile.gather_row(table, ci, [0, WINDOW_KEYS], [token + step, 0], [1, INDEX_TOPK])
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 5)
                next_cosine = pl.tile.reshape(pl.tile.slice(trig, [1, 32], [0, 0]), [32])
                next_sine = pl.tile.reshape(pl.tile.slice(trig, [1, 32], [0, 32]), [32])
                _publish_query(
                    pending, bases, query_ring, epoch + 1, table, next_cosine, next_sine, next_tail, kv, indices, extra, lane, keys, packed,
                )
        else:
            if token + step < last:
                next_count, next_end, _next_row, next_window = _panel_plan(bounds, token + step, keys, packed)
                # Normalize the current query while MTE2 reads the next one.
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 3)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 3)
                rows, next_cosine, next_sine, next_query = _load_query(
                    trig, ids, q, cos, sin, rope_positions, indices, ci, token + step, lane, keys, packed,
                )
                state = _normalize(state, sinks)
                _publish_query(
                    pending, bases, query_ring, (token - first) // step + 1, rows, next_cosine, next_sine, next_query, kv, indices, extra, lane, keys, packed,
                )
                _post_first_kv(kv_ring, kv, ids, bases, lane, (token - first) // step + 1, next_window, packed)
            else:
                state = _normalize(state, sinks)
        if count > KEY_TILE:
            tail_reset = _consume_flush(pv_box, acc, state, flags, control_row, count // KEY_TILE - 1, flushed, stamp, 2 * HEAD_TILE)
            flushed = flushed + tail_reset
        # Use the final C2V tile directly unless a prior frame contributed to the output.
        pl.system.wait_intra_block(PV_EVENT, pipe=pl.PipeType.V)
        pl.tile.mark_remote_written(pv_box)
        output = pl.tile.reshape(pv_box, [LANE_WIDTH])
        if flushed > 0:
            with pl.reg_scope(auto_sync=False):
                mask = pl.reg.full_mask(lanes=64)
                for block in pl.hardware_loop(LANE_WIDTH // 64):
                    prior = pl.reg.load(acc, block * 64, lanes=64)
                    current = pl.reg.load(output, block * 64, lanes=64)
                    _merged = pl.reg.store(output, block * 64, pl.reg.add(prior, current, mask))
            pl.system.barrier(pipe=pl.PipeType.V)
        saved = pl.tile.reshape(state, [1, STATE_SIZE])
        cosine = pl.tile.reshape(pl.tile.slice(saved, [1, 32], [0, ANGLE_BASE]), [32])
        sine = pl.tile.reshape(pl.tile.slice(saved, [1, 32], [0, ANGLE_BASE + 32]), [32])
        data, pairs = _finish_mla(output, state, cosine, sine, acc)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.set_intra_block(PV_EVENT, pipe=pl.PipeType.V)
        pl.store(pairs, [token * 4, lane * HEAD_TILE * 2], scratch, cache=pl.CachePolicy.NORMAL_LAST_VICTIM)
        pl.store(data, [token, lane * LANE_WIDTH], payload, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    return flags, payload, scratch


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
    bounds: pl.Tensor,
    flags: pl.InOut[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    keys: pl.Scalar[pl.INDEX],
    packed: pl.constexpr,
):
    # The query and index shapes identify the matching vector peer in multi-layer graphs.
    _mla_cube(q, kv, indices, ci, bounds, flags, active, keys, packed)
    flags, payload, scratch = _mla_vector(
        q, sink, kv, indices, cos, sin, rope_positions, extra, ci, bounds, flags, payload, scratch, active, keys, packed,
    )
    return flags, payload, scratch


@pl.jit.inline(auto_scope=False)
def _transpose_scales(
    scratch: pl.Tensor, scales: pl.Tensor, payload: pl.Tensor, active: pl.Scalar[pl.INT32],
    rows: pl.constexpr, heads: pl.constexpr,
):
    """Transpose scale pairs from token-major to head-major order, then pad the payload."""
    pitch = pl.tensor.dim(scales, 1)
    panels = (pitch + rows - 1) // rows * (LOCAL_H // heads)
    lanes = pl.min(panels, pl.system.available_aiv_count())
    for worker in pl.spmd(lanes, name_hint="flash_mla_scales"):
        for panel in pl.range(worker, panels, lanes):
            row = panel // (LOCAL_H // heads) * rows
            head = panel % (LOCAL_H // heads) * heads
            # Each UINT32 holds both pairs for one head. Pad only the UB pitch.
            packed = pl.load(
                scratch, [row * 4, head * 2], [rows * 4, (heads + 8) * 2],
                valid_shape=[rows * 4, heads * 2],
                target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
            )
            src = pl.tile.reinterpret_view(packed, pl.UINT32)
            dst = pl.tile.create([heads * 8, rows], dtype=pl.INT16, target_memory=pl.Mem.Vec)
            # One UINT32 per head and fragment. A masked gather returns zero
            # for all four fragments of every padded token.
            live = pl.min(pl.max(active - row, 0), rows) * 4
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 6)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 6)
            with pl.reg_scope(auto_sync=False):
                m32 = pl.reg.full_mask(lanes=64)
                active_low = pl.reg.active_mask(pl.min(live, 64), lanes=64)
                if rows == 32:
                    active_high = pl.reg.active_mask(pl.max(live - 64, 0), lanes=64)
                m16 = pl.reg.full_mask(lanes=128)
                seq = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                idx = pl.reg.muls(seq, heads + 8, m32)
                lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
                if rows == 32:
                    frag = pl.reg.bitwise_and(lane, pl.reg.broadcast(64, lanes=128, dtype=pl.UINT16), m16)
                    token = pl.reg.bitwise_and(lane, pl.reg.broadcast(31, lanes=128, dtype=pl.UINT16), m16)
                    fp = pl.reg.shift_rights(lane, 5, m16)
                    pair = pl.reg.bitwise_and(fp, pl.reg.broadcast(1, lanes=128, dtype=pl.UINT16), m16)
                    offset = pl.reg.add(frag, pl.reg.muls(token, 2, m16), m16)
                    perm = pl.reg.add(offset, pair, m16)
                else:
                    token = pl.reg.bitwise_and(lane, pl.reg.broadcast(15, lanes=128, dtype=pl.UINT16), m16)
                    fp = pl.reg.shift_rights(lane, 4, m16)
                    perm = pl.reg.add(pl.reg.muls(token, 8, m16), fp, m16)
                for h in pl.hardware_loop(heads):
                    a = pl.reg.gather(src, idx, active_low, base_offset=h)
                    if rows == 32:
                        b = pl.reg.gather(src, idx, active_high, base_offset=h + 64 * (heads + 8))
                        # Separate the four fragments before permuting the two INT16 pairs.
                        even, odd = pl.reg.dintlv(a, b)
                        x, y = pl.reg.dintlv(even, odd)
                        z = pl.reg.gather_lanes(pl.reg.interpret_cast(x, dtype=pl.INT16), perm)
                        w = pl.reg.gather_lanes(pl.reg.interpret_cast(y, dtype=pl.INT16), perm)
                        lo = pl.reg.store(dst, h * 256, z, m16, block_stride=1)
                        _hi = pl.reg.store(lo, h * 256 + 128, w, m16, block_stride=1)
                    else:
                        z = pl.reg.gather_lanes(pl.reg.interpret_cast(a, dtype=pl.INT16), perm)
                        _write = pl.reg.store(dst, h * 128, z, m16, block_stride=1)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 6)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 6)
            valid = pl.set_validshape(dst, heads * 8, pl.min(rows, pitch - row))
            pl.store(valid, [head * 8, row], scales, cache=pl.CachePolicy.NORMAL_LAST_VICTIM)
            if panel + lanes < panels:
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 6)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 6)
        # The zero-fill tile can reuse the transpose buffers once all stores have drained.
        pl.system.barrier(pipe=pl.PipeType.ALL)
        # Pad both halves of each inactive token after transposing its scales.
        first = active * 2 + worker
        end = pl.tensor.dim(payload, 0) * 2
        if first < end:
            padding = pl.tile.create([LANE_WIDTH], dtype=pl.INT8, target_memory=pl.Mem.Vec)
            with pl.reg_scope(auto_sync=False):
                zeros = pl.reg.broadcast(0, lanes=256, dtype=pl.INT8)
                for part in pl.hardware_loop(LANE_WIDTH // 256):
                    _clear = pl.reg.store(padding, part * 256, zeros)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 7)
            blank = pl.tile.reinterpret_view(padding, pl.FP8E4M3FN, shape=[1, LANE_WIDTH])
            for pad in pl.range(first, end, lanes):
                pl.store(blank, [pad // 2, (pad % 2) * LANE_WIDTH], payload, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return scales, payload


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
    if packed:
        bounds = indices
    else:
        bounds = pl.create_tensor([pl.max(1, active), 8], dtype=pl.INT32)
        if keys == WINDOW_KEYS + INDEX_TOPK:
            _ends = _scan_tail_tiles(indices, bounds, active, workers, pl.tensor.dim(kv, 0))
    pitch = pl.tensor.dim(scales, 1)
    if packed:
        capacity = (pitch + 15) // 16 * 16
    else:
        capacity = (pitch + 31) // 32 * 32
    scratch = pl.create_tensor([capacity * 4, LOCAL_H * 2], dtype=pl.INT16)
    # PyPTO has no SSBUF control tile. Each worker alternates two banks,
    # with a 32-byte atomic update per panel only when a lane must rescale.
    flags = pl.create_tensor([workers * 2, PANEL_COUNT * 8], dtype=pl.INT32)
    with pl.spmd(workers, sync_start=True, name_hint="flash_mla"):
        _flags, quantized, row_pairs = _mla_group(
            q, sink, cache, indices, cos, sin, rope_positions, compressed, ci, bounds, flags, payload, scratch, active, keys, packed,
        )

    # The dispatch boundary makes all scratch stores visible before the transpose.
    # Complete the scale stores before reusing their UB memory to pad the payload.
    if workers == 32 and active > 0 and active <= 256 and pitch == (active + 15) // 16 * 16:
        _striped, _padded = _transpose_scales(row_pairs, scales, quantized, active, 16, 16)
    else:
        if packed:
            _decode, _padded = _transpose_scales(row_pairs, scales, quantized, active, 16, LOCAL_H)
        else:
            # Split each 32-token panel across two lanes to keep all AIVs busy at 1024 tokens.
            _prefill, _padded = _transpose_scales(row_pairs, scales, quantized, active, 32, HEAD_TILE)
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


def _boundary_inputs(rows):
    """Distinguish scaling a difference from subtracting scaled logits, and exercise an odd tail."""
    query = torch.zeros(rows, LOCAL_H, HEAD_DIM, dtype=torch.bfloat16)
    kv = torch.zeros(3, HEAD_DIM, dtype=torch.bfloat16)
    # FP32 (135.63951110839844 - (-0.125)) * s rounds above 6, but scaling first gives 6.
    query[0, :, :3] = 1
    kv[0, 0] = -0.125
    kv[1, :3] = torch.tensor([136, -0.361328125, 0.0008392333984375])
    # This live key has a raw score below -1e30. The sink must not hide it.
    query[1, :, 0] = 2.0**110
    kv[2, 0] = -1
    indices = torch.full((rows, WINDOW_KEYS + INDEX_TOPK), -1, dtype=torch.int32)
    indices[0, 1], indices[0, 128], indices[1, 0] = 0, 1, 2
    return dict(
        q=query.flatten(1), indices=indices, kv=kv,
        sink=torch.full((LOCAL_H,), -1e35), cos=torch.ones(rows, 32), sin=torch.zeros(rows, 32),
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
    elif case == "boundary":
        values = _boundary_inputs(active)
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
    scale = head_dim**-0.5
    sources = [(window, window_indices, False)]
    if compressed_keys:
        sources.append((compressed, compressed_indices[:, :compressed_keys], True))
    for token_begin in range(0, tokens, 128):
        token_end = min(token_begin + 128, tokens)
        chunk = q[token_begin:token_end].float()
        maximum = chunk.new_full(chunk.shape[:-1], FP32_LOWEST)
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
                scores = torch.einsum("thd,tkd->thk", chunk, values)
                scores = scores.masked_fill(~valid.unsqueeze(1), FP32_LOWEST)
                maximum = torch.maximum(maximum, scores.amax(dim=-1))
                # FlashMLA tracks the running maximum separately from the one used for PV.
                # Each AIV rescales its 32 heads together when any scaled logit rises by > 6.
                delta = ((maximum - scale_max) * scale).unflatten(-1, (-1, head_group))
                rescale = (delta.amax(dim=-1, keepdim=True) > 6).expand_as(delta).flatten(-2)
                next_scale_max = torch.where(rescale, maximum, scale_max)
                correction = torch.exp((scale_max - next_scale_max) * scale)
                probabilities = torch.exp(scores * scale - next_scale_max.unsqueeze(-1) * scale)
                probabilities = probabilities.masked_fill(~valid.unsqueeze(1), 0)
                denominator = denominator * correction + probabilities.sum(dim=-1)
                weighted = torch.einsum("thk,tkd->thd", probabilities.bfloat16().float(), values)
                numerator = numerator * correction.unsqueeze(-1) + weighted
                scale_max = next_scale_max
        denominator = denominator + torch.exp(sink.float() - scale_max * scale)
        norm = torch.where(maximum == FP32_LOWEST, 0.0, denominator.reciprocal())
        output[token_begin:token_end] = numerator * norm.unsqueeze(-1)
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
            yield True, "boundary", 2, 0, 0
            yield True, "rope", 65, 0, 0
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
