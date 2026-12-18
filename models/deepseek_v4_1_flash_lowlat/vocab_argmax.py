# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Fold vocabulary scores into aligned winner records and exchange them across ranks."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from .config import TP_SIZE

WINNER_WORDS = 16
NO_TOKEN = 2147483647
NEG_INF_BITS = -8388608


@pl.jit.inline(auto_scope=False)
def vocab_panel_winner(
    scores: pl.Tile[[1, width], pl.FP32, pl.Mem.Vec],  # noqa: F821
    width: pl.constexpr, start: pl.Scalar[pl.INT32],
    first: pl.Scalar[pl.INT32], end: pl.Scalar[pl.INT32],
):
    """Select the lowest id among equal scores, ignoring NaNs and masked columns."""
    result = pl.tile.full([WINNER_WORDS], dtype=pl.INT32, value=0)
    values = pl.tile.reinterpret_view(result, pl.FP32)
    flat = pl.tile.reshape(scores, [width])
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        none = pl.reg.broadcast(NO_TOKEN, lanes=64, dtype=pl.INT32)
        neg_bits = pl.reg.broadcast(NEG_INF_BITS, lanes=64, dtype=pl.INT32)
        neg = pl.reg.interpret_cast(neg_bits, dtype=pl.FP32)
        low = pl.reg.broadcast(pl.cast(first, pl.INT32), lanes=64, dtype=pl.INT32)
        high = pl.reg.broadcast(pl.cast(end, pl.INT32), lanes=64, dtype=pl.INT32)
        best = neg
        tokens = none
        for part in pl.hardware_loop(width // 64):
            ids = pl.reg.index_gen(pl.cast(start + part * 64, pl.INT32), lanes=64, dtype=pl.INT32)
            vals = pl.reg.load(flat, part * 64, lanes=64)
            after_start = pl.reg.compare(ids, low, full, predicate="ge")
            before_end = pl.reg.compare(ids, high, full, predicate="lt")
            not_nan = pl.reg.compare(vals, vals, full, predicate="eq")
            valid = pl.reg.mask_and(pl.reg.mask_and(after_start, before_end), not_nan)
            higher = pl.reg.compare(vals, best, full, predicate="gt")
            equal = pl.reg.compare(vals, best, full, predicate="eq")
            earlier = pl.reg.compare(ids, tokens, full, predicate="lt")
            take = pl.reg.mask_and(valid, pl.reg.mask_or(higher, pl.reg.mask_and(equal, earlier)))
            best = pl.reg.select(take, vals, best)
            tokens = pl.reg.select(take, ids, tokens)
        peak = pl.reg.reduce_max(best, full)
        ties = pl.reg.compare(best, pl.reg.broadcast(peak, lanes=64, dtype=pl.FP32), full, predicate="eq")
        winner = pl.reg.reduce_min(pl.reg.select(ties, tokens, none), full)
        _score = pl.reg.store(values, 0, peak)
        _token = pl.reg.store(result, 1, winner)
    return pl.tile.reshape(result, [1, WINNER_WORDS])


@pl.jit.inline(auto_scope=False)
def merge_winners(
    best: pl.Tile[[1, WINNER_WORDS], pl.INT32, pl.Mem.Vec],
    candidate: pl.Tile[[1, WINNER_WORDS], pl.INT32, pl.Mem.Vec],
):
    score = pl.read(pl.tile.reinterpret_view(best, pl.FP32), [0, 0])
    other_score = pl.read(pl.tile.reinterpret_view(candidate, pl.FP32), [0, 0])
    token = pl.read(best, [0, 1])
    other_token = pl.read(candidate, [0, 1])
    if other_score > score or (other_score == score and other_token < token):
        best = candidate
    return best


@pl.jit.inline(auto_scope=False)
def fold_winner_records(
    records: pl.Tile[[capacity, WINNER_WORDS], pl.INT32, pl.Mem.Vec],  # noqa: F821
    capacity: pl.constexpr, count: pl.Scalar[pl.INDEX],
):
    words = pl.tile.reshape(records, [capacity * WINNER_WORDS])
    result = pl.tile.full([WINNER_WORDS], dtype=pl.INT32, value=0)
    values = pl.tile.reinterpret_view(result, pl.FP32)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        active = pl.reg.active_mask(count, lanes=64)
        lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        offsets = pl.reg.muls(lanes, WINNER_WORDS, full)
        bits = pl.reg.gather(words, offsets, active)
        ids = pl.reg.gather(words, pl.reg.adds(offsets, 1, full), active)
        scores = pl.reg.interpret_cast(bits, dtype=pl.FP32)
        neg_bits = pl.reg.broadcast(NEG_INF_BITS, lanes=64, dtype=pl.INT32)
        neg = pl.reg.interpret_cast(neg_bits, dtype=pl.FP32)
        scores = pl.reg.select(active, scores, neg)
        peak = pl.reg.reduce_max(scores, full)
        equal = pl.reg.compare(scores, pl.reg.broadcast(peak, lanes=64, dtype=pl.FP32), active, predicate="eq")
        missing = pl.reg.broadcast(NO_TOKEN, lanes=64, dtype=pl.INT32)
        token = pl.reg.reduce_min(pl.reg.select(equal, ids, missing), full)
        _score = pl.reg.store(values, 0, peak)
        _token = pl.reg.store(result, 1, token)
    return pl.tile.reshape(result, [1, WINNER_WORDS])


@pl.jit.inline(auto_scope=False)
def _publish_winner_rows(
    local: pl.Tensor, window: pld.DistributedTensor, ready: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], phase: pl.Scalar[pl.INDEX],
    peer: pl.Scalar[pl.INDEX], rows: pl.constexpr, ranks: pl.constexpr,
):
    if peer != rank:
        source = phase * ranks + rank
        pld.tensor.put(dst=window, peer=peer, src=local, dst_offsets=[source * rows, 0],
                       src_offsets=[0, 0], shape=[rows, WINNER_WORDS], chunk_rows=rows, chunk_cols=WINNER_WORDS)
        pld.system.notify(target=ready, peer=peer, offsets=[phase * ranks, 0], value=1, op=pld.NotifyOp.AtomicAdd)


@pl.jit.inline(auto_scope=False)
def _gather_winner_row(
    local: pl.Tensor, window: pld.DistributedTensor, ready: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], phase: pl.Scalar[pl.INDEX],
    row: pl.Scalar[pl.INDEX], rows: pl.constexpr, output: pl.Tensor, ranks: pl.constexpr,
):
    best = pl.load(local, [row, 0], [1, WINNER_WORDS])
    if ranks > 1:
        pld.system.wait(signal=ready, offsets=[phase * ranks, 0], expected=ranks - 1, cmp=pld.WaitCmp.Ge)
        for peer in pl.range(ranks):
            if peer != rank:
                source = phase * ranks + peer
                candidate = pl.load(window, [source * rows + row, 0], [1, WINNER_WORDS])
                best = merge_winners(best, candidate)
    # A fully NaN row has no valid candidate.
    if pl.read(best, [0, 1]) == NO_TOKEN:
        pl.write(best, [0, 1], pl.cast(0, pl.INT32))
    pl.store(best, [row, 0], output)


@pl.jit.inline(auto_scope=False)
def exchange_winners_subset(
    local: pl.Tensor, window: pld.DistributedTensor, ready: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], phase: pl.Scalar[pl.INDEX], rows: pl.constexpr, output: pl.Tensor, ranks: pl.constexpr,
):
    """Publish one record per row and rank, then resolve the global winners."""
    with pl.spmd(ranks, name_hint="vocab_winner_publish") as published:
        peer = pl.tile.get_block_idx()
        _publish_winner_rows(local, window, ready, rank, phase, peer, rows, ranks)
    for row in pl.spmd(rows, name_hint="vocab_winner_gather", deps=[published]):
        _gather_winner_row(local, window, ready, rank, phase, row, rows, output, ranks)
    return output

@pl.jit.inline(auto_scope=False)
def exchange_winners(
    local: pl.Tensor, window: pld.DistributedTensor, ready: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], phase: pl.Scalar[pl.INDEX], rows: pl.constexpr, output: pl.Tensor,
):
    return exchange_winners_subset(local, window, ready, rank, phase, rows, output, TP_SIZE)


@pl.jit.inline(auto_scope=False)
def exchange_target_winners(
    local: pl.Tensor, window: pld.DistributedTensor, ready: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], rows: pl.constexpr, output: pl.Tensor,
):
    if TP_SIZE == 8 and rows == 6 and pl.system.available_aiv_count() >= TP_SIZE + rows:
        # Publication workers can retire independently while row workers wait on inbound readiness.
        with pl.spmd(TP_SIZE + rows, name_hint="vocab_winner_exchange_fused"):
            worker = pl.tile.get_block_idx()
            if worker < TP_SIZE:
                _publish_winner_rows(local, window, ready, rank, 0, worker, rows, TP_SIZE)
            else:
                _gather_winner_row(local, window, ready, rank, 0, worker - TP_SIZE, rows, output, TP_SIZE)
    else:
        exchange_winners(local, window, ready, rank, 0, rows, output)
    return output
