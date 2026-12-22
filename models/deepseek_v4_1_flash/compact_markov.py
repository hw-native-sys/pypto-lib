# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Fused Markov sampling, pool publication and embedding lookup for logits without NaNs."""

import pypto.language as pl

from compact_topk import merge_topk, topk_row
from config import DECODE_BATCH, DSPARK_MARKOV_RANK, DSPARK_QUERY_WIDTH, FLASH
from sample import COMPACT_MIN_PROB, COMPACT_NEG_INF, COMPACT_POOL_SLOTS, COMPACT_SCALE, COMPACT_TOPK


# model config
VOCAB = FLASH.vocab_size
MIN_PROB_BITS = 0x2F800000  # 2**-32
MAX_PROB_BITS = 0x3F8020C5  # 1.001f
SEED_OFFSET = 1000000007
POSITION_STEP = 10000019

# tiling
LANES_TILE = 64


@pl.jit.inline(auto_scope=False)
def _single_candidate(
    probs: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    logs: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    max_p: pl.Scalar[pl.FP32],
):
    """Keep the first maximum in candidate order and its renormalized log probability."""
    winner = pl.tile.create([LANES_TILE], pl.INT32, pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=LANES_TILE)
        missing = pl.reg.broadcast(COMPACT_TOPK, lanes=LANES_TILE, dtype=pl.INT32)
        peak = pl.reg.broadcast(max_p, lanes=LANES_TILE, dtype=pl.FP32)
        best = missing
        for group in pl.hardware_loop(COMPACT_TOPK // LANES_TILE):
            off = group * LANES_TILE
            pos = pl.reg.index_gen(pl.cast(off, pl.INT32), lanes=LANES_TILE, dtype=pl.INT32)
            prob = pl.reg.load(probs, off, lanes=LANES_TILE)
            match = pl.reg.compare(prob, peak, full, predicate="eq")
            best = pl.reg.minimum(best, pl.reg.select(match, pos, missing), full)
        first = pl.reg.reduce_min(best, full)
        winner = pl.reg.store(winner, 0, first)
        selected = pl.reg.group_broadcast(first, lanes=LANES_TILE)
        log_mass = pl.reg.log(peak, full)
        minus_inf = pl.reg.broadcast(COMPACT_NEG_INF, lanes=LANES_TILE, dtype=pl.FP32)
        for group in pl.hardware_loop(COMPACT_TOPK // LANES_TILE):
            off = group * LANES_TILE
            pos = pl.reg.index_gen(pl.cast(off, pl.INT32), lanes=LANES_TILE, dtype=pl.INT32)
            keep = pl.reg.compare(pos, selected, full, predicate="eq")
            lp = pl.reg.load(logs, off, lanes=LANES_TILE)
            adjusted = pl.reg.select(keep, pl.reg.sub(lp, log_mass, full), minus_inf)
            _logs = pl.reg.store(logs, off, adjusted)
    return logs, pl.tile.read(winner, [0])


@pl.jit.inline(auto_scope=False)
def _markov_distribution(
    values: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    temperature: pl.Scalar[pl.FP32],
    top_p: pl.Scalar[pl.FP32],
):
    """Normalize the compact row and return a unique choice or a quantized CDF."""
    inv_temp = pl.const(1.0, pl.FP32) / temperature
    probs = pl.tile.create([COMPACT_TOPK], pl.FP32, pl.Mem.Vec)
    logs = pl.tile.create([COMPACT_TOPK], pl.FP32, pl.Mem.Vec)
    scratch = pl.tile.create([8 * LANES_TILE], pl.FP32, pl.Mem.Vec)
    cdf = pl.tile.create([COMPACT_TOPK], pl.UINT32, pl.Mem.Vec)

    # Reduce over 16 vectors before the lane reduction in each softmax pass.
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=LANES_TILE)
        zero = pl.reg.broadcast(0.0, lanes=LANES_TILE, dtype=pl.FP32)
        inverse = pl.reg.broadcast(inv_temp, lanes=LANES_TILE, dtype=pl.FP32)
        maxima = pl.reg.broadcast(COMPACT_NEG_INF, lanes=LANES_TILE, dtype=pl.FP32)
        for group in pl.hardware_loop(COMPACT_TOPK // LANES_TILE):
            x = pl.reg.load(values, group * LANES_TILE, lanes=LANES_TILE)
            maxima = pl.reg.maximum(maxima, x, full)
        peak = pl.reg.group_broadcast(pl.reg.reduce_max(maxima, full), lanes=LANES_TILE)
        sums = zero
        for group in pl.hardware_loop(COMPACT_TOPK // LANES_TILE):
            x = pl.reg.load(values, group * LANES_TILE, lanes=LANES_TILE)
            diff = pl.reg.sub(x, peak, full)
            weight = pl.reg.exp(pl.reg.mul(diff, inverse, full), full)
            sums = pl.reg.add(sums, weight, full)
        total = pl.reg.reduce_sum(sums, full, reassoc=True)
        norm = pl.reg.neg(pl.reg.log(pl.reg.group_broadcast(total, lanes=LANES_TILE), full), full)
        max_probs = zero
        for group in pl.hardware_loop(COMPACT_TOPK // LANES_TILE):
            off = group * LANES_TILE
            x = pl.reg.load(values, off, lanes=LANES_TILE)
            diff = pl.reg.sub(x, peak, full)
            normalized = pl.reg.mula(norm, diff, inverse, full)
            logs_write = pl.reg.store(logs, off, normalized)
            prob = pl.reg.exp(normalized, full)
            eligible = pl.reg.compares(prob, COMPACT_MIN_PROB, full, predicate="ge")
            clean = pl.reg.select(eligible, prob, zero)
            max_probs = pl.reg.maximum(max_probs, clean, full)
            probs_write = pl.reg.store(probs, off, clean)
        max_prob = pl.reg.reduce_max(max_probs, full)
        scratch = pl.reg.store(scratch, 7 * LANES_TILE, max_prob)

    max_p = pl.tile.read(scratch, [7 * LANES_TILE])
    choice = pl.const(-1, pl.INT32)
    if top_p >= COMPACT_MIN_PROB and top_p < 1.0 and max_p >= top_p:
        logs, choice = _single_candidate(probs, logs, max_p)
    else:
        logs, cdf = _markov_cdf(probs, logs, scratch, cdf, max_p, top_p)
    return logs, cdf, choice


@pl.jit.inline(auto_scope=False)
def _runner_up(
    probs: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    max_p: pl.Scalar[pl.FP32],
):
    """Find the second probability in descending order, including ties."""
    result = pl.tile.create([LANES_TILE], pl.FP32, pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=LANES_TILE)
        peak = pl.reg.broadcast(max_p, lanes=LANES_TILE, dtype=pl.FP32)
        zero = pl.reg.broadcast(0.0, lanes=LANES_TILE, dtype=pl.FP32)
        next_best = zero
        peak_sums = zero
        for group in pl.hardware_loop(COMPACT_TOPK // LANES_TILE):
            prob = pl.reg.load(probs, group * LANES_TILE, lanes=LANES_TILE)
            match = pl.reg.compare(prob, peak, full, predicate="eq")
            peak_sums = pl.reg.add(peak_sums, pl.reg.select(match, prob, zero), full)
            next_best = pl.reg.maximum(next_best, pl.reg.select(match, zero, prob), full)
        mass = pl.reg.group_broadcast(pl.reg.reduce_sum(peak_sums, full, reassoc=True), lanes=LANES_TILE)
        second = pl.reg.group_broadcast(pl.reg.reduce_max(next_best, full), lanes=LANES_TILE)
        tied = pl.reg.compare(mass, peak, full, predicate="gt")
        result = pl.reg.store(result, 0, pl.reg.select(tied, peak, second))
    bits = pl.reinterpret_view(result, pl.INT32)
    return pl.tile.read(result, [0]), pl.tile.read(bits, [0])


@pl.jit.inline(auto_scope=False)
def _markov_cdf(
    probs: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    logs: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    scratch: pl.Tile[[8 * LANES_TILE], pl.FP32, pl.Mem.Vec],
    cdf: pl.Tile[[COMPACT_TOPK], pl.UINT32, pl.Mem.Vec],
    max_p: pl.Scalar[pl.FP32],
    top_p: pl.Scalar[pl.FP32],
):
    """Filter ties in candidate order and build the quantized CDF."""
    if top_p < 1.0:
        target = top_p
        if top_p <= 0.0:
            target = pl.const(0.0, pl.FP32)
        bits = pl.reinterpret_view(scratch, pl.INT32)
        max_bits = pl.tile.read(bits, [7 * LANES_TILE])
        low = max_bits
        above = pl.const(0.0, pl.FP32)
        # Two candidates can cover the target only if twice the peak reaches it.
        search = max_p < target
        if search and max_p + max_p >= target:
            second, second_bits = _runner_up(probs, max_p)
            search = max_p + second < target
            if max_p + second >= target:
                low = second_bits
                if second < max_p:
                    above = max_p
        if search:
            # Search the positive IEEE-754 bit interval with seven pivots per pass.
            low = pl.const(MIN_PROB_BITS, pl.INT32)
            high = pl.cast(pl.min(max_bits + 1, MAX_PROB_BITS), pl.INT32)
            if high <= low:
                high = pl.cast(low + 1, pl.INT32)
            for search_round in pl.range(10):
                width = high - low
                if width > 1:
                    if width <= 8:
                        q1 = pl.cast(pl.min(low + 1, high), pl.INT32)
                        q2 = pl.cast(pl.min(low + 2, high), pl.INT32)
                        q3 = pl.cast(pl.min(low + 3, high), pl.INT32)
                        q4 = pl.cast(pl.min(low + 4, high), pl.INT32)
                        q5 = pl.cast(pl.min(low + 5, high), pl.INT32)
                        q6 = pl.cast(pl.min(low + 6, high), pl.INT32)
                        q7 = pl.cast(pl.min(low + 7, high), pl.INT32)
                    else:
                        q1 = pl.cast(low + ((width * 1) >> 3), pl.INT32)
                        q2 = pl.cast(low + ((width * 2) >> 3), pl.INT32)
                        q3 = pl.cast(low + ((width * 3) >> 3), pl.INT32)
                        q4 = pl.cast(low + ((width * 4) >> 3), pl.INT32)
                        q5 = pl.cast(low + ((width * 5) >> 3), pl.INT32)
                        q6 = pl.cast(low + ((width * 6) >> 3), pl.INT32)
                        q7 = pl.cast(low + ((width * 7) >> 3), pl.INT32)
                    with pl.reg_scope():
                        active = pl.reg.full_mask(lanes=LANES_TILE)
                        blank = pl.reg.broadcast(0.0, lanes=LANES_TILE, dtype=pl.FP32)
                        b1 = pl.reg.broadcast(q1, lanes=LANES_TILE, dtype=pl.INT32)
                        pivot1 = pl.reg.interpret_cast(b1, dtype=pl.FP32)
                        s1 = blank
                        b2 = pl.reg.broadcast(q2, lanes=LANES_TILE, dtype=pl.INT32)
                        pivot2 = pl.reg.interpret_cast(b2, dtype=pl.FP32)
                        s2 = blank
                        b3 = pl.reg.broadcast(q3, lanes=LANES_TILE, dtype=pl.INT32)
                        pivot3 = pl.reg.interpret_cast(b3, dtype=pl.FP32)
                        s3 = blank
                        b4 = pl.reg.broadcast(q4, lanes=LANES_TILE, dtype=pl.INT32)
                        pivot4 = pl.reg.interpret_cast(b4, dtype=pl.FP32)
                        s4 = blank
                        b5 = pl.reg.broadcast(q5, lanes=LANES_TILE, dtype=pl.INT32)
                        pivot5 = pl.reg.interpret_cast(b5, dtype=pl.FP32)
                        s5 = blank
                        b6 = pl.reg.broadcast(q6, lanes=LANES_TILE, dtype=pl.INT32)
                        pivot6 = pl.reg.interpret_cast(b6, dtype=pl.FP32)
                        s6 = blank
                        b7 = pl.reg.broadcast(q7, lanes=LANES_TILE, dtype=pl.INT32)
                        pivot7 = pl.reg.interpret_cast(b7, dtype=pl.FP32)
                        s7 = blank
                        for group in pl.hardware_loop(COMPACT_TOPK // LANES_TILE):
                            p = pl.reg.load(probs, group * LANES_TILE, lanes=LANES_TILE)
                            hit1 = pl.reg.compare(p, pivot1, active, predicate="ge")
                            s1 = pl.reg.add(s1, pl.reg.select(hit1, p, blank), active)
                            hit2 = pl.reg.compare(p, pivot2, active, predicate="ge")
                            s2 = pl.reg.add(s2, pl.reg.select(hit2, p, blank), active)
                            hit3 = pl.reg.compare(p, pivot3, active, predicate="ge")
                            s3 = pl.reg.add(s3, pl.reg.select(hit3, p, blank), active)
                            hit4 = pl.reg.compare(p, pivot4, active, predicate="ge")
                            s4 = pl.reg.add(s4, pl.reg.select(hit4, p, blank), active)
                            hit5 = pl.reg.compare(p, pivot5, active, predicate="ge")
                            s5 = pl.reg.add(s5, pl.reg.select(hit5, p, blank), active)
                            hit6 = pl.reg.compare(p, pivot6, active, predicate="ge")
                            s6 = pl.reg.add(s6, pl.reg.select(hit6, p, blank), active)
                            hit7 = pl.reg.compare(p, pivot7, active, predicate="ge")
                            s7 = pl.reg.add(s7, pl.reg.select(hit7, p, blank), active)
                        sum1 = pl.reg.reduce_sum(s1, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 0 * LANES_TILE, sum1)
                        sum2 = pl.reg.reduce_sum(s2, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 1 * LANES_TILE, sum2)
                        sum3 = pl.reg.reduce_sum(s3, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 2 * LANES_TILE, sum3)
                        sum4 = pl.reg.reduce_sum(s4, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 3 * LANES_TILE, sum4)
                        sum5 = pl.reg.reduce_sum(s5, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 4 * LANES_TILE, sum5)
                        sum6 = pl.reg.reduce_sum(s6, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 5 * LANES_TILE, sum6)
                        sum7 = pl.reg.reduce_sum(s7, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 6 * LANES_TILE, sum7)
                    m1 = pl.tile.read(scratch, [0 * LANES_TILE])
                    m2 = pl.tile.read(scratch, [1 * LANES_TILE])
                    m3 = pl.tile.read(scratch, [2 * LANES_TILE])
                    m4 = pl.tile.read(scratch, [3 * LANES_TILE])
                    m5 = pl.tile.read(scratch, [4 * LANES_TILE])
                    m6 = pl.tile.read(scratch, [5 * LANES_TILE])
                    m7 = pl.tile.read(scratch, [6 * LANES_TILE])
                    if m7 >= target:
                        low = q7
                    elif m6 >= target:
                        low = q6
                        high = q7
                        above = m7
                    elif m5 >= target:
                        low = q5
                        high = q6
                        above = m6
                    elif m4 >= target:
                        low = q4
                        high = q5
                        above = m5
                    elif m3 >= target:
                        low = q3
                        high = q4
                        above = m4
                    elif m2 >= target:
                        low = q2
                        high = q3
                        above = m3
                    elif m1 >= target:
                        low = q1
                        high = q2
                        above = m2
                    else:
                        high = q1
                        above = m1

        # Retain all probabilities above the pivot and exactly the required equal entries.
        keep = pl.tile.create([COMPACT_TOPK], pl.INT32, pl.Mem.Vec)
        with pl.reg_scope():
            filter_active = pl.reg.full_mask(lanes=LANES_TILE)
            floor_bits = pl.reg.broadcast(low, lanes=LANES_TILE, dtype=pl.INT32)
            boundary = pl.reg.interpret_cast(floor_bits, dtype=pl.FP32)
            target_v = pl.reg.broadcast(target, lanes=LANES_TILE, dtype=pl.FP32)
            above_v = pl.reg.broadcast(above, lanes=LANES_TILE, dtype=pl.FP32)
            need = pl.reg.div(pl.reg.sub(target_v, above_v, filter_active), boundary, filter_active)
            need = pl.reg.minimums(pl.reg.maximums(need, 0.0, filter_active), 1024.0, filter_active)
            quota = pl.reg.convert(need, dtype=pl.INT32, rounding="C", saturate=True)
            zeros = pl.reg.broadcast(0, lanes=LANES_TILE, dtype=pl.INT32)
            ones = pl.reg.broadcast(1, lanes=LANES_TILE, dtype=pl.INT32)
            empty = pl.reg.broadcast(0.0, lanes=LANES_TILE, dtype=pl.FP32)
            carry = zeros
            kept_sums = empty
            for filter_group in pl.hardware_loop(COMPACT_TOPK // LANES_TILE):
                filter_off = filter_group * LANES_TILE
                filter_p = pl.reg.load(probs, filter_off, lanes=LANES_TILE)
                equal = pl.reg.compare(filter_p, boundary, filter_active, predicate="eq")
                strict = pl.reg.compare(filter_p, boundary, filter_active, predicate="gt")
                prior = pl.reg.mask_prefix_sum(equal)
                inclusive = pl.reg.add(prior, pl.reg.select(equal, ones, zeros), filter_active)
                rank = pl.reg.add(inclusive, carry, filter_active)
                tie = pl.reg.compare(rank, quota, equal, predicate="le")
                selected = pl.reg.mask_or(strict, tie)
                kept_sums = pl.reg.add(kept_sums, pl.reg.select(selected, filter_p, empty), filter_active)
                mask_write = pl.reg.store(keep, filter_off, pl.reg.select(selected, ones, zeros))
                carry = pl.reg.duplicate_highest(rank)
            kept_mass = pl.reg.reduce_sum(kept_sums, filter_active, reassoc=True)
            log_mass = pl.reg.log(pl.reg.group_broadcast(kept_mass, lanes=LANES_TILE), filter_active)
            minus_inf = pl.reg.broadcast(COMPACT_NEG_INF, lanes=LANES_TILE, dtype=pl.FP32)
            for filter_group in pl.hardware_loop(COMPACT_TOPK // LANES_TILE):
                filter_off = filter_group * LANES_TILE
                lp = pl.reg.load(logs, filter_off, lanes=LANES_TILE)
                code = pl.reg.load(keep, filter_off, lanes=LANES_TILE)
                filter_valid = pl.reg.compare(code, ones, filter_active, predicate="eq")
                adjusted = pl.reg.select(filter_valid, pl.reg.sub(lp, log_mass, filter_active), minus_inf)
                adjusted_write = pl.reg.store(logs, filter_off, adjusted)
                prob_write = pl.reg.store(probs, filter_off, pl.reg.exp(adjusted, filter_active))

    # Inclusive CDF of individual probabilities truncated after scaling by 2**31.
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=LANES_TILE)
        lane = pl.reg.index_gen(0, lanes=LANES_TILE, dtype=pl.INT32)
        int_zero = pl.reg.broadcast(0, lanes=LANES_TILE, dtype=pl.INT32)
        prefix_carry = int_zero
        for cdf_group in pl.hardware_loop(COMPACT_TOPK // LANES_TILE):
            cdf_off = cdf_group * LANES_TILE
            cdf_p = pl.reg.load(probs, cdf_off, lanes=LANES_TILE)
            scaled = pl.reg.muls(cdf_p, COMPACT_SCALE, mask)
            prefix = pl.reg.convert(scaled, dtype=pl.INT32, rounding="Z", saturate=True)
            for shift in pl.unroll(6):
                distance = pl.cast(1 << shift, pl.INT32)
                idx = pl.reg.adds(lane, -distance, mask)
                idx = pl.reg.maximum(idx, int_zero, mask)
                shifted = pl.reg.gather_lanes(prefix, idx)
                cdf_valid = pl.reg.compares(lane, distance, mask, predicate="ge")
                prefix = pl.reg.add(prefix, pl.reg.select(cdf_valid, shifted, int_zero), mask)
            cumulative = pl.reg.add(prefix, prefix_carry, mask)
            cdf_write = pl.reg.store(cdf, cdf_off, pl.reg.interpret_cast(cumulative, dtype=pl.UINT32))
            prefix_carry = pl.reg.duplicate_highest(cumulative)
    return logs, cdf


@pl.jit.inline(auto_scope=False)
def _markov_draw(
    seed: pl.Scalar[pl.UINT64],
    sequence: pl.Scalar[pl.UINT64],
    total: pl.Scalar[pl.UINT32],
):
    """Draw an unbiased CDF target from consecutive Philox4x32-10 blocks."""
    cutoff = pl.const(0xFFFFFFFF, pl.UINT32) // total * total
    draw = cutoff
    block = pl.const(0, pl.UINT64)
    while draw >= cutoff:
        c0 = pl.cast(block, pl.UINT32)
        c1 = pl.cast(block >> 32, pl.UINT32)
        c2 = pl.cast(sequence, pl.UINT32)
        c3 = pl.cast(sequence >> 32, pl.UINT32)
        key0 = pl.cast(seed, pl.UINT32)
        key1 = pl.cast(seed >> 32, pl.UINT32)
        for round_id in pl.range(10):
            a = pl.cast(c0, pl.UINT64) * pl.const(0xD2511F53, pl.UINT64)
            b = pl.cast(c2, pl.UINT64) * pl.const(0xCD9E8D57, pl.UINT64)
            c0 = pl.cast(b >> 32, pl.UINT32) ^ c1 ^ key0
            c1 = pl.cast(b, pl.UINT32)
            c2 = pl.cast(a >> 32, pl.UINT32) ^ c3 ^ key1
            c3 = pl.cast(a, pl.UINT32)
            key0 = key0 + pl.const(0x9E3779B9, pl.UINT32)
            key1 = key1 + pl.const(0xBB67AE85, pl.UINT32)
        draw = c0
        if draw >= cutoff:
            draw = c1
        if draw >= cutoff:
            draw = c2
        if draw >= cutoff:
            draw = c3
        block = block + pl.const(1, pl.UINT64)
    return draw % total


@pl.jit.aiv
def markov_topk_shard(
    logits: pl.Tensor,
    shard_vals: pl.Out[pl.Tensor],
    shard_ids: pl.Out[pl.Tensor],
    step: pl.Scalar[pl.INT64],
    shards: pl.constexpr,
):
    """Select candidates independently in each contiguous vocabulary partition."""
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    col = pl.cast(step, pl.INDEX)
    for item in pl.range(worker, DECODE_BATCH * shards, workers):
        row = item // shards
        start = (item % shards) * (VOCAB // shards)
        source = row * DSPARK_QUERY_WIDTH + col
        values, ids = topk_row(logits, source, start, VOCAB // shards)
        shard_vals = pl.tile.store(pl.reshape(values, [1, COMPACT_TOPK]), [item, 0], shard_vals)
        shard_ids = pl.tile.store(pl.reshape(ids, [1, COMPACT_TOPK]), [item, 0], shard_ids)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return shard_vals, shard_ids


@pl.jit.aiv
def markov_topk(
    logits: pl.Tensor,
    temperatures: pl.Tensor,
    top_ps: pl.Tensor,
    offsets: pl.Tensor,
    positions: pl.Tensor,
    seeds: pl.Tensor,
    slots: pl.Tensor,
    w1: pl.Tensor,
    confidence_dep: pl.Tensor,
    tokens: pl.InOut[pl.Tensor],
    token_pool: pl.InOut[pl.Tensor],
    index_pool: pl.InOut[pl.Tensor],
    prob_pool: pl.InOut[pl.Tensor],
    next_emb: pl.InOut[pl.Tensor],
    shard_vals: pl.InOut[pl.Tensor],
    shard_ids: pl.InOut[pl.Tensor],
    step: pl.Scalar[pl.INT64],
    shards: pl.constexpr,
):
    """Merge shard winners or scan the full vocabulary and sample in local memory."""
    # confidence_dep anchors the last proposal behind the confidence task.
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    col = pl.cast(step, pl.INDEX)
    for row in pl.range(worker, DECODE_BATCH, workers):
        if shards > 1:
            values, ids = merge_topk(shard_vals, shard_ids, row, shards)
        else:
            source = row * DSPARK_QUERY_WIDTH + col
            values, ids = topk_row(logits, source, pl.cast(0, pl.INDEX), VOCAB)

        # Publish the candidate pool for live request slots.
        slot = pl.tensor.read(slots, [row], cache=pl.CachePolicy.DCACHE_BYPASS)
        publish = slot > 0 and slot < COMPACT_POOL_SLOTS
        dest = pl.cast(slot, pl.INDEX) * DSPARK_QUERY_WIDTH + col
        if publish:
            id_row = pl.reshape(ids, [1, COMPACT_TOPK])
            index_pool = pl.tile.store(id_row, [dest, 0], index_pool, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        temperature = pl.tensor.read(temperatures, [row])
        top_p = pl.tensor.read(top_ps, [row])
        logs, cdf, choice = _markov_distribution(values, temperature, top_p)
        if publish:
            log_row = pl.reshape(logs, [1, COMPACT_TOPK])
            prob_pool = pl.tile.store(log_row, [dest, 0], prob_pool, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)

        # Locate the first CDF entry strictly greater than the draw.
        total = pl.const(0, pl.UINT32)
        if choice < 0:
            total = pl.tile.read(cdf, [COMPACT_TOPK - 1])
        if total > pl.const(0, pl.UINT32):
            base = pl.tensor.read(seeds, [row], cache=pl.CachePolicy.DCACHE_BYPASS)
            position = pl.tensor.read(positions, [row], cache=pl.CachePolicy.DCACHE_BYPASS)
            offset = pl.tensor.read(offsets, [row], cache=pl.CachePolicy.DCACHE_BYPASS)
            seed = pl.cast(base, pl.UINT64) + pl.const(SEED_OFFSET, pl.UINT64)
            pos = pl.cast(position, pl.INT64) + pl.cast(offset, pl.INT64)
            seq = pos + (step + pl.const(1, pl.INT64)) * pl.const(POSITION_STEP, pl.INT64)
            sequence = pl.cast(seq * pl.const(3, pl.INT64), pl.UINT64)
            draw = _markov_draw(seed, sequence, total)
            left = pl.cast(0, pl.INDEX)
            right = pl.cast(COMPACT_TOPK - 1, pl.INDEX)
            for level in pl.range(10):
                mid = (left + right) >> 1
                if pl.tile.read(cdf, [mid]) > draw:
                    right = mid
                else:
                    left = mid + 1
            choice = pl.cast(left, pl.INT32)
        if choice >= 0:
            token = pl.tile.read(ids, [pl.cast(choice, pl.INDEX)])
            pl.tensor.write(tokens, [row, col], token, cache=pl.CachePolicy.DCACHE_BYPASS)
        else:
            # A zero-mass row retains its existing proposal.
            token = pl.tensor.read(tokens, [row, col], cache=pl.CachePolicy.DCACHE_BYPASS)
        if publish:
            pl.tensor.write(token_pool, [dest], token, cache=pl.CachePolicy.DCACHE_BYPASS)

        # Gather the next W1 row only when another proposal step follows.
        if col + 1 < DSPARK_QUERY_WIDTH:
            if token >= 0 and token < VOCAB:
                idx = pl.cast(token, pl.INDEX)
                emb = pl.tile.load(w1, [idx, 0], [1, DSPARK_MARKOV_RANK], target_memory=pl.Mem.Vec)
                next_emb = pl.tile.store(emb, [row, 0], next_emb)
            else:
                empty = pl.tile.full([1, DSPARK_MARKOV_RANK], pl.BF16, 0)
                next_emb = pl.tile.store(empty, [row, 0], next_emb)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return tokens, token_pool, index_pool, prob_pool, next_emb, shard_vals, shard_ids
