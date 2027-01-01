# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Stable BF16 attention TopK for the second vector core of Q-B."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl

from .config import BLOCK_SIZE, FLASH, HAS_OUTER_CALENDAR_HASH, HEAD_DIM, LOCAL_H, Q_LORA, T_PAD
from .qkv_proj_rope import _qb_project, _qb_rotate

INDEX_TOPK = FLASH.index_topk
PAGE = 2048
BATCH = 8
CAPACITY = INDEX_TOPK + BATCH * PAGE
MAX_BLOCKS = FLASH.max_position_embeddings // BLOCK_SIZE


@pl.jit.inline(auto_scope=False)
def _select_vector(
    keys: pl.Tile[[CAPACITY], pl.UINT16, pl.Mem.Vec],
    high_hist: pl.Tile[[256], pl.UINT16, pl.Mem.Vec],
    positions: pl.Tile[[INDEX_TOPK], pl.UINT16, pl.Mem.Vec],
    scratch: pl.Tile[[CAPACITY], pl.UINT16, pl.Mem.Vec],
    count: pl.Scalar[pl.INDEX],
):
    """Use cumulative histograms to find the kth key and the last tie to retain."""
    threshold = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    high_threshold = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    boundary_tile = pl.tile.create([128], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    low_hist = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    bytes_view = pl.tile.reinterpret_view(keys, pl.UINT8, shape=[2 * CAPACITY])
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        all_bytes = pl.reg.full_mask(lanes=256)
        rank = pl.reg.broadcast(pl.cast(count - INDEX_TOPK + 1, pl.UINT16), lanes=128, dtype=pl.UINT16)
        first = pl.reg.load(high_hist, 0, lanes=128)
        second = pl.reg.load(high_hist, 128, lanes=128)
        full = pl.reg.full_mask(lanes=128)
        indices0 = pl.reg.interpret_cast(pl.reg.index_gen(0, lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
        indices1 = pl.reg.interpret_cast(pl.reg.index_gen(128, lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
        min0 = pl.reg.select(pl.reg.compare(first, rank, full, predicate="ge"), indices0,
                             pl.reg.broadcast(65535, lanes=128, dtype=pl.UINT16))
        min1 = pl.reg.select(pl.reg.compare(second, rank, full, predicate="ge"), indices1,
                             pl.reg.broadcast(65535, lanes=128, dtype=pl.UINT16))
        lowest = pl.reg.reduce_min(pl.reg.minimum(min0, min1, full), full)
        bin_id = pl.reg.broadcast(lowest, lanes=128, dtype=pl.UINT16)
        before0 = pl.reg.select(pl.reg.compare(indices0, bin_id, full, predicate="lt"), first,
                                pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16))
        before1 = pl.reg.select(pl.reg.compare(indices1, bin_id, full, predicate="lt"), second,
                                pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16))
        before = pl.reg.broadcast(pl.reg.reduce_max(pl.reg.maximum(before0, before1, full), full),
                                  lanes=128, dtype=pl.UINT16)
        high = bin_id
        local_rank = pl.reg.sub(rank, before, full)
        _high = pl.reg.store(high_threshold, 0, high)
        _rank = pl.reg.store(high_threshold, 128, local_rank)
        high_bits = pl.reg.interpret_cast(high, dtype=pl.UINT8)
        prefix, _ = pl.reg.dintlv(high_bits, high_bits, all_bytes)
        empty = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT16)
        for step, (even, odd) in pl.hardware_loop(count // 512, init_values=(empty, empty)):
            start = step * 1024
            lo0, hi0 = pl.reg.dintlv(pl.reg.load(bytes_view, start, lanes=256),
                                    pl.reg.load(bytes_view, start + 256, lanes=256), all_bytes)
            lo1, hi1 = pl.reg.dintlv(pl.reg.load(bytes_view, start + 512, lanes=256),
                                    pl.reg.load(bytes_view, start + 768, lanes=256), all_bytes)
            row0 = pl.reg.compare(hi0, prefix, all_bytes, predicate="eq")
            row1 = pl.reg.compare(hi1, prefix, all_bytes, predicate="eq")
            running0, running1 = pl.yield_(pl.reg.chist(even, lo0, row0), pl.reg.chist(odd, lo1, row1))
        combined = pl.reg.add(running0, running1, pl.reg.full_mask(lanes=256))
        _hist = pl.reg.store(low_hist, 0, combined)
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        high = pl.reg.load(high_threshold, 0, lanes=128)
        rank = pl.reg.load(high_threshold, 128, lanes=128)
        first = pl.reg.load(low_hist, 0, lanes=128)
        second = pl.reg.load(low_hist, 128, lanes=128)
        full = pl.reg.full_mask(lanes=128)
        indices0 = pl.reg.interpret_cast(pl.reg.index_gen(0, lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
        indices1 = pl.reg.interpret_cast(pl.reg.index_gen(128, lanes=128, dtype=pl.INT16), dtype=pl.UINT16)
        min0 = pl.reg.select(pl.reg.compare(first, rank, full, predicate="ge"), indices0,
                             pl.reg.broadcast(65535, lanes=128, dtype=pl.UINT16))
        min1 = pl.reg.select(pl.reg.compare(second, rank, full, predicate="ge"), indices1,
                             pl.reg.broadcast(65535, lanes=128, dtype=pl.UINT16))
        lowest = pl.reg.reduce_min(pl.reg.minimum(min0, min1, full), full)
        bin_id = pl.reg.broadcast(lowest, lanes=128, dtype=pl.UINT16)
        count0 = pl.reg.select(pl.reg.compare(indices0, bin_id, full, predicate="eq"), first,
                               pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16))
        count1 = pl.reg.select(pl.reg.compare(indices1, bin_id, full, predicate="eq"), second,
                               pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16))
        through = pl.reg.broadcast(pl.reg.reduce_max(pl.reg.maximum(count0, count1, full), full),
                                   lanes=128, dtype=pl.UINT16)
        low = bin_id
        residual = pl.reg.sub(through, rank, full)
        cutoff = pl.reg.bitwise_or(pl.reg.shift_lefts(high, 8, full), low, full)
        _key = pl.reg.store(threshold, 0, cutoff)
        _quota = pl.reg.store(threshold, 128, residual)
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope(auto_sync=False):
        # The rank loads and the sequential tie stream use disjoint UB ranges.
        pl.reg.mem_bar("VV_ALL")
        full = pl.reg.full_mask(lanes=128)
        cutoff = pl.reg.load(threshold, 0, lanes=128)
        collected = pl.reg.squeeze_store_init(scratch)
        for step, (state,) in pl.range(count // 128, init_values=(collected,)):
            key = pl.reg.load(keys, step * 128, lanes=128)
            tie = pl.reg.compare(key, cutoff, full, predicate="eq")
            pos = pl.reg.interpret_cast(pl.reg.index_gen(pl.cast(step * 128, pl.INT16), lanes=128, dtype=pl.INT16),
                                        dtype=pl.UINT16)
            updated = pl.reg.squeeze_store_step(state, scratch, pos, tie)
            ties_done = pl.yield_(updated)
        ties = pl.reg.squeeze_store_flush(ties_done, scratch)
        pl.reg.mem_bar("VV_ALL")
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=128)
        residual = pl.reg.load(threshold, 128, lanes=128)
        _boundary = pl.reg.store(boundary_tile, 0, pl.reg.gather(ties, residual, full))
    pl.system.barrier(pipe=pl.PipeType.V)
    with pl.reg_scope(auto_sync=False):
        # Order the boundary and output initialization before the output stream.
        pl.reg.mem_bar("VV_ALL")
        full = pl.reg.full_mask(lanes=128)
        cutoff = pl.reg.load(threshold, 0, lanes=128)
        boundary = pl.reg.load(boundary_tile, 0, lanes=128)
        packed = pl.reg.squeeze_store_init(positions)
        for step, (pick_state,) in pl.range(count // 128, init_values=(packed,)):
            key = pl.reg.load(keys, step * 128, lanes=128)
            valid = pl.reg.compares(key, 0, full, predicate="gt")
            gt = pl.reg.compare(key, cutoff, valid, predicate="gt")
            eq = pl.reg.compare(key, cutoff, valid, predicate="eq")
            pos = pl.reg.interpret_cast(pl.reg.index_gen(pl.cast(step * 128, pl.INT16), lanes=128, dtype=pl.INT16),
                                        dtype=pl.UINT16)
            early = pl.reg.compare(pos, boundary, eq, predicate="le")
            keep = pl.reg.mask_or(gt, early)
            updated = pl.reg.squeeze_store_step(pick_state, positions, pos, keep)
            done = pl.yield_(updated)
        selected = pl.reg.squeeze_store_flush(done, positions)
        pl.reg.mem_bar("VV_ALL")
    return selected


@pl.jit.inline(auto_scope=False)
def _compact(values: pl.Tile[[CAPACITY], pl.UINT16, pl.Mem.Vec], width: pl.Scalar[pl.INDEX]):
    """Find the cutoff by cumulative byte histograms, then retain ties in scan order."""
    high_hist = pl.tile.create([256], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    rank_bytes = pl.tile.reinterpret_view(values, pl.UINT8, shape=[2 * CAPACITY])
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=256)
        initial = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT16)
        for chunk, (even, odd) in pl.hardware_loop(width // 512, init_values=(initial, initial)):
            column = chunk * 1024
            _, hi0 = pl.reg.dintlv(pl.reg.load(rank_bytes, column, lanes=256),
                                  pl.reg.load(rank_bytes, column + 256, lanes=256), mask)
            _, hi1 = pl.reg.dintlv(pl.reg.load(rank_bytes, column + 512, lanes=256),
                                  pl.reg.load(rank_bytes, column + 768, lanes=256), mask)
            hist0, hist1 = pl.yield_(pl.reg.chist(even, hi0, mask), pl.reg.chist(odd, hi1, mask))
        _histogram = pl.reg.store(high_hist, 0, pl.reg.add(hist0, hist1, mask))
    positions = pl.tile.full([INDEX_TOPK], dtype=pl.UINT16, value=65535)
    scratch = pl.tile.create([CAPACITY], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    positions = _select_vector(values, high_hist, positions, scratch, width)
    return positions


@pl.jit.inline(auto_scope=False)
def _scan(
    scores: pl.Tensor, row: pl.Scalar[pl.INDEX], length: pl.Scalar[pl.INDEX],
):
    """Keep 512 winners per batch. Only batch offsets fit in uint16, global positions use int32."""
    pages = (length + PAGE - 1) // PAGE
    size = pl.max(1, pages - 2)
    tail = (length - PAGE + 127) // 128 * 128
    first = pl.tile.load(scores, [row, 0], [1, 16], target_memory=pl.Mem.Vec)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.S, 1)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.S, 1)
    bits = pl.tile.reinterpret_view(first, pl.UINT16, shape=[16])
    # Preserve the reference permutation. The second scan page starts at the aligned tail.
    seed0 = pl.cast(pl.tile.read(bits, [0]), pl.INDEX) ^ (length % 65536)
    seed1 = (pl.cast(pl.tile.read(bits, [1]), pl.INDEX) ^ (length // 65536)) % size
    pl.system.set_flag(pl.PipeType.S, pl.PipeType.V, 1)
    pl.system.wait_flag(pl.PipeType.S, pl.PipeType.V, 1)
    previous = pl.tile.full([INDEX_TOPK], dtype=pl.INT32, value=0)
    winners = pl.tile.full([INDEX_TOPK], dtype=pl.UINT16, value=0)
    for start in pl.range(0, pages, BATCH):
        count = pl.min(BATCH, pages - start)
        origins = pl.tile.create([16], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        # DMA rounds the last transfer up. Explicit limits keep padded zeros below negative scores.
        limits = pl.tile.create([16], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        raw = pl.tile.create([BATCH * 16, 128], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 1)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 1)
        for j in pl.range(count):
            logical = start + j
            base = logical * PAGE
            live = pl.min(PAGE, length - base)
            if pages > 2:
                if logical == 1:
                    base = tail
                    live = length - tail
                elif logical == pages - 1:
                    base = (pages - 2) * PAGE
                    live = tail - base
                else:
                    index = pl.max(0, logical - 1)
                    perm = (index * 65537 + seed0) % size
                    base = (((size + seed1 - perm) * 65521 + seed1) % size) * PAGE
                    live = PAGE
            _origin = pl.tile.write(origins, [j], pl.cast(base, pl.INT32))
            _limit = pl.tile.write(limits, [j], pl.cast(live, pl.UINT16))
            raw = pl.tile.gather_row(
                raw, scores, [j * 16, 0], [row + base // 128, 0], [BATCH * 16, 128],
                valid_shape=[(live + 127) // 128, 128],
            )
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        pl.system.set_flag(pl.PipeType.S, pl.PipeType.V, 1)
        pl.system.wait_flag(pl.PipeType.S, pl.PipeType.V, 1)
        data = pl.tile.reinterpret_view(raw, pl.UINT16, shape=[BATCH * PAGE])
        keys = pl.tile.create([CAPACITY], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=128)
            sign = pl.reg.broadcast(32768, lanes=128, dtype=pl.UINT16)
            for i in pl.hardware_loop(INDEX_TOPK // 128):
                _prior = pl.reg.store(keys, i * 128, pl.reg.load(winners, i * 128, lanes=128))
            for i in pl.hardware_loop(count * (PAGE // 128)):
                value = pl.reg.load(data, i * 128, lanes=128)
                signed = pl.reg.interpret_cast(value, dtype=pl.INT16)
                plane = pl.reg.interpret_cast(pl.reg.shift_rights(signed, 15, mask), dtype=pl.UINT16)
                key = pl.reg.bitwise_xor(value, pl.reg.bitwise_or(plane, sign, mask), mask)
                signed_idx = pl.reg.index_gen(pl.cast(i * 128, pl.INT16), lanes=128, dtype=pl.INT16)
                local_idx = pl.reg.interpret_cast(signed_idx, dtype=pl.UINT16)
                page_idx = pl.reg.shift_rights(local_idx, 11, mask)
                bound = pl.reg.gather(limits, page_idx, mask)
                within = pl.reg.bitwise_and(local_idx, pl.reg.broadcast(PAGE - 1, lanes=128, dtype=pl.UINT16), mask)
                valid = pl.reg.compare(within, bound, mask, predicate="lt")
                padded = pl.reg.select(valid, key, pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16))
                _key = pl.reg.store(keys, INDEX_TOPK + i * 128, padded)
        pl.system.barrier(pipe=pl.PipeType.V)
        picks = _compact(keys, INDEX_TOPK + count * PAGE)
        next_pos = pl.tile.create([INDEX_TOPK], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        pl.system.barrier(pipe=pl.PipeType.V)
        with pl.reg_scope():
            all16 = pl.reg.full_mask(lanes=128)
            all32 = pl.reg.full_mask(lanes=64)
            offset = pl.reg.broadcast(INDEX_TOPK, lanes=64, dtype=pl.INT32)
            inner = pl.reg.broadcast(PAGE - 1, lanes=64, dtype=pl.INT32)
            for part in pl.hardware_loop(INDEX_TOPK // 128):
                pick = pl.reg.load(picks, part * 128, lanes=128)
                _keys = pl.reg.store(winners, part * 128, pl.reg.gather(keys, pick, all16))
            for part in pl.hardware_loop(INDEX_TOPK // 64):
                pick32 = pl.reg.load(picks, part * 64, lanes=64)
                slot = pl.reg.convert(pick32, dtype=pl.UINT32)
                pos = pl.reg.interpret_cast(slot, dtype=pl.INT32)
                old = pl.reg.compare(pos, offset, all32, predicate="lt")
                new = pl.reg.compare(pos, offset, all32, predicate="ge")
                carry = pl.reg.gather(previous, slot, old)
                local = pl.reg.sub(pos, offset, new)
                page = pl.reg.interpret_cast(pl.reg.shift_rights(local, 11, all32), dtype=pl.UINT32)
                origin = pl.reg.gather(origins, page, new)
                current = pl.reg.add(origin, pl.reg.bitwise_and(local, inner, new), new)
                _pos = pl.reg.store(next_pos, part * 64, pl.reg.select(old, carry, current))
        pl.system.barrier(pipe=pl.PipeType.V)
        with pl.reg_scope():
            for part in pl.hardware_loop(INDEX_TOPK // 64):
                _carry = pl.reg.store(previous, part * 64, pl.reg.load(next_pos, part * 64, lanes=64))
        pl.system.barrier(pipe=pl.PipeType.V)
    return previous


@pl.jit.inline(auto_scope=False)
def attention_topk(
    scores: pl.Tensor, lengths: pl.Tensor, table: pl.Tensor, requests: pl.Tensor,
    columns: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INT32], shift: pl.Scalar[pl.INT32], output: pl.Tensor,
):
    """Map selected logical offsets to physical rows and fill inactive outputs with -1."""
    stride = pl.tensor.dim(scores, 0) // T_PAD
    for row in pl.range(pl.tile.get_block_idx(), T_PAD, pl.tile.get_block_num()):
        # Metadata is produced on other cores. Read it through DMA on every invocation.
        ids = pl.tile.load(requests, [0], [T_PAD], target_memory=pl.Mem.Vec)
        visible = pl.tile.load(lengths, [0], [T_PAD], target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.S, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.S, 0)
        request = pl.tile.read(ids, [row])
        length = pl.cast(pl.min(pl.tile.read(visible, [row]), stride * 128), pl.INDEX)
        pl.system.set_flag(pl.PipeType.S, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.S, pl.PipeType.V, 0)
        result = pl.tile.full([INDEX_TOPK], dtype=pl.INT32, value=-1)
        if row < active and length > 0 and request >= 0 and request < pl.tensor.dim(table, 0) // columns:
            if length > INDEX_TOPK:
                selected = _scan(scores, row * stride, length)
            else:
                selected = pl.tile.create([INDEX_TOPK], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    for part in pl.hardware_loop(INDEX_TOPK // 64):
                        seq = pl.reg.index_gen(pl.cast(part * 64, pl.INT32), lanes=64, dtype=pl.INT32)
                        _logical = pl.reg.store(selected, part * 64, seq)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
            blocks = pl.tile.load(table, [request * columns], [MAX_BLOCKS], valid_shape=[columns],
                                   target_memory=pl.Mem.Vec)
            limit = pl.cast(length, pl.INT32)
            low = pl.cast((1 << shift) - 1, pl.INT32)
            amount = pl.cast(shift, pl.INT16)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.barrier(pipe=pl.PipeType.V)
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=64)
                invalid = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                inner = pl.reg.broadcast(low, lanes=64, dtype=pl.INT32)
                for chunk in pl.hardware_loop(INDEX_TOPK // 64):
                    logical = pl.reg.load(selected, chunk * 64, lanes=64)
                    valid = pl.reg.compares(logical, limit, mask, predicate="lt")
                    block = pl.reg.interpret_cast(pl.reg.shift_rights(logical, amount, mask), dtype=pl.UINT32)
                    base = pl.reg.gather(blocks, block, valid)
                    physical = pl.reg.add(pl.reg.shift_lefts(base, amount, mask), pl.reg.bitwise_and(logical, inner, mask), mask)
                    _mapped = pl.reg.store(result, chunk * 64, pl.reg.select(valid, physical, invalid))
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        output = pl.store(pl.reshape(result, [1, INDEX_TOPK]), [row, 0], output)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.fence()
    return output


@pl.jit.incore(level=pl.Level.AIC)
def _qb_pick_cube(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    wq_b: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ],
    wq_b_scale: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    scores: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    requests: pl.Tensor,
    columns: pl.Scalar[pl.INDEX],
    shift: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    indices: pl.Out[pl.Tensor],
    query: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    peer = pl.system.import_peer_buffer(name="query_tile", peer_func="_qb_pick_vector")
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=8192, slot_num=2, id=0)
    _qb_project(qb_payload, qb_scales, wq_b, wq_b_scale)
    return indices, query


@pl.jit.incore(level=pl.Level.AIV)
def _qb_pick_vector(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    wq_b: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ],
    wq_b_scale: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    scores: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    requests: pl.Tensor,
    columns: pl.Scalar[pl.INDEX],
    shift: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    indices: pl.Out[pl.Tensor],
    query: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    ring = pl.system.reserve_buffer(name="query_tile", size=16384)
    pl.system.aiv_initialize_pipe(ring, dir_mask=1, slot_size=8192, slot_num=2, id=0)
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    if lane == 0:
        query = _qb_rotate(worker, rope_cos, rope_sin, num_tokens, query, manual_sync=True)
    else:
        indices = attention_topk(scores, lengths, table, requests, columns, num_tokens, shift, indices)
    return indices, query


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _qb_pick(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    wq_b: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ],
    wq_b_scale: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    scores: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    requests: pl.Tensor,
    columns: pl.Scalar[pl.INDEX],
    shift: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    indices: pl.Out[pl.Tensor],
    query: pl.Out[pl.Tensor],
):
    indices, query = _qb_pick_cube(
        qb_payload,
        qb_scales,
        wq_b,
        wq_b_scale,
        rope_cos,
        rope_sin,
        scores,
        lengths,
        table,
        requests,
        columns,
        shift,
        num_tokens,
        indices,
        query,
    )
    indices, query = _qb_pick_vector(
        qb_payload,
        qb_scales,
        wq_b,
        wq_b_scale,
        rope_cos,
        rope_sin,
        scores,
        lengths,
        table,
        requests,
        columns,
        shift,
        num_tokens,
        indices,
        query,
    )
    return indices, query


@pl.jit.inline(auto_scope=False)
def query_topk(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    scores: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    requests: pl.Tensor,
    shift: pl.constexpr,
    num_tokens: pl.Scalar[pl.INT32],
    indices: pl.Tensor,
    query: pl.Tensor,
):
    """Pair the Q-B cube and RoPE on AIV0 with full attention selection on AIV1."""
    wq_b_nz: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN, pl.NZ] = wq_b[:, :]
    # Both refresh types share one mixed kernel, which requires identical physical row strides.
    columns = pl.tensor.dim(table, 1)
    flat_table = pl.reshape(table, [pl.tensor.dim(table, 0) * columns])
    panels = pl.reshape(scores, [pl.tensor.dim(scores, 0) * (pl.tensor.dim(scores, 1) // 128), 128])
    with pl.spmd(
        pl.min(32, pl.system.available_cluster_count()), name_hint="query_topk", allow_early_resolve=True
    ):
        _indices, _query = _qb_pick(
            qb_payload,
            qb_scales,
            wq_b_nz,
            wq_b_scale,
            rope_cos,
            rope_sin,
            panels,
            lengths,
            flat_table,
            requests,
            columns,
            pl.cast(shift, pl.INT32),
            num_tokens,
            indices,
            query,
        )


if __name__ == "__main__":
    import argparse

    import torch

    from golden import run

    from .config import TP_SIZE
    from .decode_indexer import deepseek_select_attention
    from .validation import operator_specs

    QUERY_WIDTH = LOCAL_H * HEAD_DIM
    ROPE_DIM = FLASH.qk_rope_head_dim

    @pl.jit
    def select_test(
        payload: pl.Tensor[[16, Q_LORA], pl.FP8E4M3FN], scales: pl.Tensor[[1, 16 * (Q_LORA // 32)], pl.FP8E8M0],
        weight: pl.Tensor[[Q_LORA, QUERY_WIDTH], pl.FP8E4M3FN], scale: pl.Tensor[[Q_LORA // 32, QUERY_WIDTH], pl.FP8E8M0],
        cos: pl.Tensor[[16, 32], pl.FP32], sin: pl.Tensor[[16, 32], pl.FP32],
        scores: pl.Tensor[[16, 131328], pl.BF16], lengths: pl.Tensor[[16], pl.INT32],
        table: pl.Tensor[[1, 1026], pl.INT32], requests: pl.Tensor[[16], pl.INT32],
        out: pl.Out[pl.Tensor[[16, INDEX_TOPK], pl.INT32]], reference: pl.Out[pl.Tensor[[16, INDEX_TOPK], pl.INT32]],
        query: pl.Out[pl.Tensor[[16, QUERY_WIDTH], pl.BF16]],
    ):
        if HAS_OUTER_CALENDAR_HASH:
            pl.system.set_outer_calendar_hash(0)
        active = pl.cast(15, pl.INT32)
        query_topk(payload, scales, weight, scale, cos, sin, scores, lengths, table, requests, 7, active, out, query)
        deepseek_select_attention(scores, lengths, table, requests, reference, active, 128, False)
        return out, reference, query

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--tp", type=int, choices=(2, 4, 8), default=TP_SIZE)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", default=None)
    args = parser.parse_args()
    torch.manual_seed(1)
    scores = torch.randn(16, 131328, dtype=torch.bfloat16)
    scores[8] = 0
    scores[9:12] = torch.randint(-2, 4, (3, 131328)).bfloat16()
    lengths = torch.tensor([0, 1, 511, 512, 513, 4096, 4097, 8192, 131078, 65538, 16384, 16385,
                            65536, 131072, 131078, 5000], dtype=torch.int32)
    table = torch.arange(1025, -1, -1, dtype=torch.int32).reshape(1, -1)
    # Unit MX inputs give an exact Q-B dot product. A quarter turn also checks the RoPE stores.
    inputs = dict(scores=scores, lengths=lengths, table=table, requests=torch.zeros(16, dtype=torch.int32),
                  payload=torch.ones(16, Q_LORA).to(torch.float8_e4m3fn),
                  weight=torch.ones(Q_LORA, QUERY_WIDTH).to(torch.float8_e4m3fn),
                  scales=torch.full((1, 16 * (Q_LORA // 32)), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
                  scale=torch.full((Q_LORA // 32, QUERY_WIDTH), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
                  cos=0, sin=1)
    result = run(fn=select_test, specs=operator_specs(select_test, inputs), compile_only=args.compile_only,
                 runtime_dir=args.runtime_dir, config=dict(backend_type="a5", execution_mode=False, device_id=args.device),
                 a5_default_runtime="host_build_graph", return_tensors=True)
    if not result.passed:
        raise SystemExit(result.error or 1)
    if not args.compile_only:
        torch.testing.assert_close(result.tensors["out"], result.tensors["reference"], rtol=0, atol=0)
        actual = result.tensors["query"][:15].reshape(15, LOCAL_H, HEAD_DIM)
        expected = torch.full_like(actual, Q_LORA)
        expected[:, :, -ROPE_DIM::2] = -Q_LORA
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
