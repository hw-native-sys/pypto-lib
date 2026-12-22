# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Streaming radix TopK comparison for finite b64 logits, in page visitation order."""

import argparse
from pathlib import Path

import pypto.language as pl
import torch

from golden import TensorSpec, run

ROWS = 256
VOCAB = 129280
K = 1024
PAGE = 2048
PAGES = 64
WARMUP = 3
TAIL_START = 127232
PENULTIMATE = 126976
LANES = 64
CAPACITY = 13568
KEEP = K
BYTES = 256
BINS = 256
OVERFLOW = K + 4096
NEG_INF = float('-inf')


@pl.jit.inline(auto_scope=False)
def rebuild(
    input_tile: pl.Tile[[CAPACITY], pl.FP32, pl.Mem.Vec],
    length: pl.Scalar[pl.INDEX],
    high_count: pl.Tile[[BINS], pl.UINT16, pl.Mem.Vec],
):
    byte_tile = pl.reinterpret_view(input_tile, pl.UINT8)
    byte_tile = pl.reshape(byte_tile, [CAPACITY * 4])
    count = pl.tile.create([BINS], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    pivot_words = pl.tile.create([640], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    packed = pl.tile.full([KEEP], pl.INT32, -1)
    with pl.reg_scope():
        mask16 = pl.reg.full_mask(lanes=128)
        mask8 = pl.reg.full_mask(lanes=256)
        one16 = pl.reg.active_mask(1, lanes=128)
        zero16 = pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16)
        last16 = pl.reg.broadcast(127, lanes=128, dtype=pl.UINT16)
        ff16 = pl.reg.broadcast(255, lanes=128, dtype=pl.UINT16)
        inf16 = pl.reg.broadcast(65535, lanes=128, dtype=pl.UINT16)
        idxlo = pl.reg.index_gen(0, lanes=128, dtype=pl.INT16)
        idxlo = pl.reg.interpret_cast(idxlo, dtype=pl.UINT16)
        idxhi = pl.reg.index_gen(128, lanes=128, dtype=pl.INT16)
        idxhi = pl.reg.interpret_cast(idxhi, dtype=pl.UINT16)
        rank16 = pl.reg.broadcast(KEEP, lanes=128, dtype=pl.UINT16)
        sign_flip = zero16
        flip8 = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT8)
        raw3_16 = zero16
        raw2_16 = zero16
        raw1_16 = zero16
        raw0_16 = zero16
        raw3_byte = flip8
        raw2_byte = flip8
        raw1_byte = flip8
        for step in pl.unroll(4):
            if step == 0:
                low = pl.reg.load(high_count, 0, lanes=128)
                high = pl.reg.load(high_count, 128, lanes=128)
            else:
                acc = pl.reg.broadcast(0, lanes=BINS, dtype=pl.UINT16)
                for block in pl.hardware_loop((length + BYTES - 1) // BYTES):
                    off = block * BYTES * 4
                    aa = pl.reg.load(byte_tile, off, lanes=BYTES)
                    bb = pl.reg.load(byte_tile, off + BYTES, lanes=BYTES)
                    cc = pl.reg.load(byte_tile, off + 2 * BYTES, lanes=BYTES)
                    dd = pl.reg.load(byte_tile, off + 3 * BYTES, lanes=BYTES)
                    even01, odd01 = pl.reg.dintlv(aa, bb)
                    even23, odd23 = pl.reg.dintlv(cc, dd)
                    byte1, byte3 = pl.reg.dintlv(odd01, odd23)
                    byte0, byte2 = pl.reg.dintlv(even01, even23)
                    remaining = length - block * BYTES
                    full_span = pl.cast(remaining >= BYTES, pl.INDEX)
                    nvalid = remaining - (remaining - BYTES) * full_span
                    active = pl.reg.active_mask(nvalid, lanes=BYTES)
                    matched3 = pl.reg.compare(byte3, raw3_byte, active, predicate='eq')
                    if step == 1:
                        digit2 = pl.reg.bitwise_xor(byte2, flip8, mask8)
                        acc = pl.reg.chist(acc, digit2, matched3)
                    elif step == 2:
                        matched2 = pl.reg.compare(byte2, raw2_byte, matched3, predicate='eq')
                        digit1 = pl.reg.bitwise_xor(byte1, flip8, mask8)
                        acc = pl.reg.chist(acc, digit1, matched2)
                    else:
                        match2 = pl.reg.compare(byte2, raw2_byte, matched3, predicate='eq')
                        match1 = pl.reg.compare(byte1, raw1_byte, match2, predicate='eq')
                        digit0 = pl.reg.bitwise_xor(byte0, flip8, mask8)
                        acc = pl.reg.chist(acc, digit0, match1)
                ca_write = pl.reg.store(count, 0, acc)
                pl.reg.mem_bar('VST_VLD')
                low = pl.reg.load(count, 0, lanes=128)
                high = pl.reg.load(count, 128, lanes=128)
                pl.reg.mem_bar('VLD_VST')
            total16 = pl.reg.gather_lanes(high, last16)
            sought16 = rank16
            if step != 0:
                sought16 = pl.reg.sub(total16, rank16, mask16)
                sought16 = pl.reg.adds(sought16, 1, mask16)
            hit_lo = pl.reg.compare(low, sought16, mask16, predicate='ge')
            hit_hi = pl.reg.compare(high, sought16, mask16, predicate='ge')
            buckets_lo = pl.reg.select(hit_lo, idxlo, inf16)
            buckets_hi = pl.reg.select(hit_hi, idxhi, inf16)
            buckets = pl.reg.minimum(buckets_lo, buckets_hi, mask16)
            bucket16 = pl.reg.reduce_min(buckets, mask16)
            bucket16 = pl.reg.group_broadcast(bucket16, lanes=128)
            lookup16 = bucket16
            if step == 0:
                lookup16 = pl.reg.adds(bucket16, -1, mask16)
            inner16 = pl.reg.bitwise_and(lookup16, last16, mask16)
            hits_high = pl.reg.compares(lookup16, 128, mask16, predicate='ge')
            hits_lo = pl.reg.gather_lanes(low, inner16)
            hits_hi = pl.reg.gather_lanes(high, inner16)
            histogram_value = pl.reg.select(hits_high, hits_hi, hits_lo)
            if step == 0:
                empty_bucket = pl.reg.compares(bucket16, 0, mask16, predicate='eq')
                above = pl.reg.select(empty_bucket, zero16, histogram_value)
                rank16 = pl.reg.sub(rank16, above, mask16)
                negative_bucket = pl.reg.compares(bucket16, 128, mask16, predicate='ge')
                sign_flip = pl.reg.select(negative_bucket, ff16, zero16)
                sign_bytes = pl.reg.interpret_cast(sign_flip, dtype=pl.UINT8)
                flip8, _sign_padding = pl.reg.dintlv(sign_bytes, sign_bytes)
                positive_bits = pl.reg.bitwise_xor(bucket16, last16, mask16)
                raw3_16 = pl.reg.select(negative_bucket, bucket16, positive_bits)
                raw3_bits = pl.reg.interpret_cast(raw3_16, dtype=pl.UINT8)
                raw3_byte, _raw3_padding = pl.reg.dintlv(raw3_bits, raw3_bits)
            else:
                greater = pl.reg.sub(total16, histogram_value, mask16)
                rank16 = pl.reg.sub(rank16, greater, mask16)
                raw_digit = pl.reg.bitwise_xor(bucket16, sign_flip, mask16)
                if step == 1:
                    raw2_16 = raw_digit
                    raw2_bits = pl.reg.interpret_cast(raw2_16, dtype=pl.UINT8)
                    raw2_byte, _raw2_padding = pl.reg.dintlv(raw2_bits, raw2_bits)
                elif step == 2:
                    raw1_16 = raw_digit
                    raw1_bits = pl.reg.interpret_cast(raw1_16, dtype=pl.UINT8)
                    raw1_byte, _raw1_padding = pl.reg.dintlv(raw1_bits, raw1_bits)
                else:
                    raw0_16 = raw_digit
        r3_store = pl.reg.store(pivot_words, 0, raw3_16, one16)
        r2_store = pl.reg.store(pivot_words, 128, raw2_16, one16)
        r1_store = pl.reg.store(pivot_words, 256, raw1_16, one16)
        r0_store = pl.reg.store(pivot_words, 384, raw0_16, one16)
        rank_store = pl.reg.store(pivot_words, 512, rank16, one16)
    raw3 = pl.cast(pl.tile.read(pivot_words, [0]), pl.INDEX)
    raw2 = pl.cast(pl.tile.read(pivot_words, [128]), pl.INDEX)
    raw1 = pl.cast(pl.tile.read(pivot_words, [256]), pl.INDEX)
    raw0 = pl.cast(pl.tile.read(pivot_words, [384]), pl.INDEX)
    rank = pl.cast(pl.tile.read(pivot_words, [512]), pl.INDEX)
    negative = pl.cast(raw3 >= 128, pl.INDEX)
    pivot = (raw3 << 24) | (raw2 << 16) | (raw1 << 8) | raw0
    key = pivot ^ 0x80000000
    if negative != 0:
        key = pivot ^ 0xffffffff
    positions = pl.reinterpret_view(input_tile, pl.INT32)
    positions = pl.reshape(positions, [CAPACITY])
    with pl.reg_scope():
        compact_mask = pl.reg.full_mask(lanes=64)
        compact_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
        compact_last = pl.reg.broadcast(63, lanes=64, dtype=pl.INT32)
        compact_zero = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
        compact_one = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
        compact_positive_mask = pl.reg.broadcast(-2147483648, lanes=64, dtype=pl.INT32)
        compact_negative_mask = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
        compact_threshold = pl.reg.broadcast(pl.cast(key, pl.UINT32), lanes=64, dtype=pl.UINT32)
        compact_equal_count = compact_zero
        compact_total = compact_zero
        for compact_block in pl.hardware_loop((length + 63) // 64):
            compact_off = compact_block * 64
            compact_bits = pl.reg.load(positions, compact_off, lanes=64)
            compact_negative = pl.reg.compares(compact_bits, 0, compact_mask, predicate='lt')
            compact_flip = pl.reg.select(compact_negative, compact_negative_mask, compact_positive_mask)
            compact_keys = pl.reg.bitwise_xor(compact_bits, compact_flip, compact_mask)
            compact_keys = pl.reg.interpret_cast(compact_keys, dtype=pl.UINT32)
            compact_remaining = length - compact_block * 64
            compact_full = pl.cast(compact_remaining >= 64, pl.INDEX)
            compact_nvalid = compact_remaining - (compact_remaining - 64) * compact_full
            compact_active = pl.reg.active_mask(compact_nvalid, lanes=64)
            compact_equal = pl.reg.compare(compact_keys, compact_threshold, compact_active, predicate='eq')
            compact_higher = pl.reg.compare(compact_keys, compact_threshold, compact_active, predicate='gt')
            compact_equal_scan = pl.reg.select(compact_equal, compact_one, compact_zero)
            for equal_stage in pl.unroll(6):
                equal_distance = pl.cast(1 << equal_stage, pl.INT32)
                equal_peer = pl.reg.adds(compact_lane, -equal_distance, compact_mask)
                equal_peer = pl.reg.bitwise_and(equal_peer, compact_last, compact_mask)
                equal_value = pl.reg.gather_lanes(compact_equal_scan, equal_peer)
                equal_valid = pl.reg.compares(compact_lane, equal_distance, compact_mask, predicate='ge')
                equal_value = pl.reg.select(equal_valid, equal_value, compact_zero)
                compact_equal_scan = pl.reg.add(compact_equal_scan, equal_value, compact_mask)
            compact_equal_scan = pl.reg.add(compact_equal_scan, compact_equal_count, compact_mask)
            compact_equal_count = pl.reg.gather_lanes(compact_equal_scan, compact_last)
            compact_within_rank = pl.reg.compares(compact_equal_scan, pl.cast(rank, pl.INT32), compact_mask, predicate='le')
            compact_take = pl.reg.mask_and(compact_equal, compact_within_rank)
            compact_keep = pl.reg.mask_or(compact_higher, compact_take)
            compact_scan = pl.reg.select(compact_keep, compact_one, compact_zero)
            for keep_stage in pl.unroll(6):
                keep_distance = pl.cast(1 << keep_stage, pl.INT32)
                keep_peer = pl.reg.adds(compact_lane, -keep_distance, compact_mask)
                keep_peer = pl.reg.bitwise_and(keep_peer, compact_last, compact_mask)
                keep_value = pl.reg.gather_lanes(compact_scan, keep_peer)
                keep_valid = pl.reg.compares(compact_lane, keep_distance, compact_mask, predicate='ge')
                keep_value = pl.reg.select(keep_valid, keep_value, compact_zero)
                compact_scan = pl.reg.add(compact_scan, keep_value, compact_mask)
            compact_scan = pl.reg.add(compact_scan, compact_total, compact_mask)
            compact_total = pl.reg.gather_lanes(compact_scan, compact_last)
            compact_index = pl.reg.adds(compact_scan, -1, compact_mask)
            compact_index = pl.reg.select(compact_keep, compact_index, compact_zero)
            compact_index = pl.reg.interpret_cast(compact_index, dtype=pl.UINT32)
            compact_positions = pl.reg.adds(compact_lane, pl.cast(compact_off, pl.INT32), compact_mask)
            compact_write = pl.reg.scatter(packed, compact_index, compact_positions, compact_keep)
    return packed, pivot


@pl.jit.inline(auto_scope=False)
def update_histogram(
    values: pl.Tile[[CAPACITY], pl.FP32, pl.Mem.Vec],
    length: pl.Scalar[pl.INDEX],
    begin: pl.Scalar[pl.INDEX],
    high_count: pl.Tile[[BINS], pl.UINT16, pl.Mem.Vec],
):
    value_bytes = pl.reinterpret_view(values, pl.UINT8)
    with pl.reg_scope():
        accum = pl.reg.load(high_count, lanes=BINS)
        update_mask = pl.reg.full_mask(lanes=BYTES)
        update_flip = pl.reg.broadcast(127, lanes=BYTES, dtype=pl.UINT8)
        span = length - begin
        for update_block in pl.hardware_loop((span + BYTES - 1) // BYTES):
            update_pos = begin + update_block * BYTES
            update_off = update_pos * 4
            update_a = pl.reg.load(value_bytes, update_off, lanes=BYTES)
            update_b = pl.reg.load(value_bytes, update_off + BYTES, lanes=BYTES)
            update_c = pl.reg.load(value_bytes, update_off + 2 * BYTES, lanes=BYTES)
            update_d = pl.reg.load(value_bytes, update_off + 3 * BYTES, lanes=BYTES)
            _even_ab, odd_ab = pl.reg.dintlv(update_a, update_b)
            _even_cd, odd_cd = pl.reg.dintlv(update_c, update_d)
            _byte_one, high = pl.reg.dintlv(odd_ab, odd_cd)
            high_signed = pl.reg.interpret_cast(high, dtype=pl.INT8)
            high_nonnegative = pl.reg.compares(high_signed, 0, update_mask, predicate='ge')
            high_flip = pl.reg.bitwise_xor(high, update_flip, update_mask)
            high_digit = pl.reg.select(high_nonnegative, high_flip, high)
            update_rem = length - update_pos
            update_full = pl.cast(update_rem >= BYTES, pl.INDEX)
            update_active = update_rem - (update_rem - BYTES) * update_full
            high_valid = pl.reg.active_mask(update_active, lanes=BYTES)
            accum = pl.reg.chist(accum, high_digit, high_valid)
        bins_mask = pl.reg.full_mask(lanes=BINS)
        accum = pl.reg.minimums(accum, KEEP + 1, bins_mask)
        high_count = pl.reg.store(high_count, 0, accum)
    return high_count


@pl.jit.inline(auto_scope=False)
def append_page(
    scores: pl.Tile[[PAGE], pl.FP32, pl.Mem.Vec],
    base: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX],
    threshold: pl.Scalar[pl.INT32], source_count: pl.Scalar[pl.INDEX],
    cand_values: pl.Tile[[CAPACITY], pl.FP32, pl.Mem.Vec],
    cand_indices: pl.Tile[[CAPACITY], pl.INT32, pl.Mem.Vec],
    append_state: pl.Tile[[LANES], pl.INT32, pl.Mem.Vec],
):
    with pl.reg_scope():
        append_mask = pl.reg.full_mask(lanes=LANES)
        append_lane = pl.reg.index_gen(0, lanes=LANES, dtype=pl.INT32)
        append_last = pl.reg.broadcast(LANES - 1, lanes=LANES, dtype=pl.INT32)
        append_zero = pl.reg.broadcast(0, lanes=LANES, dtype=pl.INT32)
        append_one = pl.reg.broadcast(1, lanes=LANES, dtype=pl.INT32)
        append_running = pl.reg.broadcast(pl.cast(source_count, pl.INT32), lanes=LANES, dtype=pl.INT32)
        append_cut_bits = pl.reg.broadcast(threshold, lanes=LANES, dtype=pl.INT32)
        append_cut = pl.reg.interpret_cast(append_cut_bits, dtype=pl.FP32)
        for append_block in pl.hardware_loop((count + LANES - 1) // LANES):
            append_off = append_block * LANES
            append_data = pl.reg.load(scores, append_off, lanes=LANES)
            append_rem = count - append_off
            append_is_full = pl.cast(append_rem >= LANES, pl.INDEX)
            append_nvalid = append_rem - (append_rem - LANES) * append_is_full
            append_active = pl.reg.active_mask(append_nvalid, lanes=LANES)
            append_keep = pl.reg.compare(append_data, append_cut, append_active, predicate='gt')
            append_scan = pl.reg.select(append_keep, append_one, append_zero)
            for append_iter in pl.unroll(6):
                append_dist = pl.cast(1 << append_iter, pl.INT32)
                append_peer = pl.reg.adds(append_lane, -append_dist, append_mask)
                append_peer = pl.reg.bitwise_and(append_peer, append_last, append_mask)
                append_other = pl.reg.gather_lanes(append_scan, append_peer)
                append_valid = pl.reg.compares(append_lane, append_dist, append_mask, predicate='ge')
                append_other = pl.reg.select(append_valid, append_other, append_zero)
                append_scan = pl.reg.add(append_scan, append_other, append_mask)
            append_scan = pl.reg.add(append_scan, append_running, append_mask)
            append_running = pl.reg.gather_lanes(append_scan, append_last)
            append_scatter = pl.reg.adds(append_scan, -1, append_mask)
            append_scatter = pl.reg.select(append_keep, append_scatter, append_zero)
            append_scatter = pl.reg.interpret_cast(append_scatter, dtype=pl.UINT32)
            append_pos = pl.reg.adds(append_lane, pl.cast(base + append_off, pl.INT32), append_mask)
            append_values_write = pl.reg.scatter(cand_values, append_scatter, append_data, append_keep)
            append_indices_write = pl.reg.scatter(cand_indices, append_scatter, append_pos, append_keep)
        append_state = pl.reg.store(append_state, 0, append_running, pl.reg.active_mask(1, lanes=LANES))
    source_count = pl.cast(pl.tile.read(append_state, [0]), pl.INDEX)
    return source_count


@pl.jit.inline(auto_scope=False)
def map_page(logical: pl.Scalar[pl.INDEX], seed0: pl.Scalar[pl.INDEX], seed1: pl.Scalar[pl.INDEX]):
    base = pl.cast(TAIL_START, pl.INDEX)
    count = pl.cast(PAGE, pl.INDEX)
    if logical == PAGES - 1:
        base = pl.cast(PENULTIMATE, pl.INDEX)
        count = pl.cast(TAIL_START - PENULTIMATE, pl.INDEX)
    elif logical != WARMUP - 1:
        virtual = logical
        if logical >= WARMUP - 1:
            virtual = logical - 1
        virtual = (virtual * 65537 + seed0) % (PAGES - 2)
        reflected = seed1 - virtual
        if virtual > seed1:
            reflected = PAGES - 2 + seed1 - virtual
        physical = (reflected * 65521 + seed1) % (PAGES - 2)
        base = physical * PAGE
    return base, count


@pl.jit.aiv
def topk_aiv(
    logits: pl.Tensor[[ROWS, VOCAB], pl.FP32],
    selected_values: pl.Out[pl.Tensor[[ROWS, K], pl.FP32]],
    selected_ids: pl.Out[pl.Tensor[[ROWS, K], pl.INT32]],
):
    row = pl.tile.get_block_idx()
    seed_ub = pl.tile.load(logits, [row, 0], [1, 8], target_memory=pl.Mem.Vec)
    seed_bits = pl.reinterpret_view(seed_ub, pl.INT32)
    first = pl.tile.read(seed_bits, [0, 0]) ^ VOCAB
    seed0 = pl.cast(first & 65535, pl.INDEX)
    seed1 = pl.cast((first >> 16) & 65535, pl.INDEX) % (PAGES - 2)
    cand_values = pl.tile.create([CAPACITY], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    cand_indices = pl.tile.create([CAPACITY], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    sticky_hist = pl.tile.full([BINS], pl.UINT16, 0)
    append_state = pl.tile.full([LANES], pl.INT32, 0)
    result_values = pl.tile.full([K], pl.FP32, 0.0)
    result_indices = pl.tile.full([K], pl.INT32, 0)
    source_count = pl.cast(0, pl.INDEX)
    counted = pl.cast(0, pl.INDEX)
    threshold = pl.cast(-8388608, pl.INT32)
    for block in pl.range(17):
        first = pl.cast(0, pl.INDEX)
        size = pl.cast(WARMUP, pl.INDEX)
        if block != 0:
            first = WARMUP + (block - 1) * 4
            size = pl.cast(4, pl.INDEX)
            if block == 16:
                size = pl.cast(1, pl.INDEX)
        base_0 = pl.cast(0, pl.INDEX)
        n_0 = pl.cast(0, pl.INDEX)
        if size > 0:
            base_0, n_0 = map_page(first + 0, seed0, seed1)
        page_0: pl.Tile[[1, PAGE], pl.FP32, pl.MemRef('stage_0'), pl.Mem.Vec] = pl.tile.load(
            logits, [row, base_0], [1, PAGE], [1, n_0], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
        )
        page_data_0 = pl.reshape(page_0, [PAGE])
        base_1 = pl.cast(0, pl.INDEX)
        n_1 = pl.cast(0, pl.INDEX)
        if size > 1:
            base_1, n_1 = map_page(first + 1, seed0, seed1)
        page_1: pl.Tile[[1, PAGE], pl.FP32, pl.MemRef('stage_1'), pl.Mem.Vec] = pl.tile.load(
            logits, [row, base_1], [1, PAGE], [1, n_1], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
        )
        page_data_1 = pl.reshape(page_1, [PAGE])
        base_2 = pl.cast(0, pl.INDEX)
        n_2 = pl.cast(0, pl.INDEX)
        if size > 2:
            base_2, n_2 = map_page(first + 2, seed0, seed1)
        page_2: pl.Tile[[1, PAGE], pl.FP32, pl.MemRef('stage_2'), pl.Mem.Vec] = pl.tile.load(
            logits, [row, base_2], [1, PAGE], [1, n_2], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
        )
        page_data_2 = pl.reshape(page_2, [PAGE])
        base_3 = pl.cast(0, pl.INDEX)
        n_3 = pl.cast(0, pl.INDEX)
        if size > 3:
            base_3, n_3 = map_page(first + 3, seed0, seed1)
        page_3: pl.Tile[[1, PAGE], pl.FP32, pl.MemRef('stage_3'), pl.Mem.Vec] = pl.tile.load(
            logits, [row, base_3], [1, PAGE], [1, n_3], target_memory=pl.Mem.Vec, cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
        )
        page_data_3 = pl.reshape(page_3, [PAGE])
        squeezed_block = pl.tile.full([4 * PAGE], pl.UINT32, 4294967295)
        with pl.reg_scope():
            input_full = pl.reg.full_mask(lanes=LANES)
            cut_bits = pl.reg.broadcast(threshold, lanes=LANES, dtype=pl.INT32)
            cut_value = pl.reg.interpret_cast(cut_bits, dtype=pl.FP32)
            stream = pl.reg.squeeze_store_init(squeezed_block)
            for s0_block in pl.hardware_loop(n_0 // LANES):
                s0_offset = s0_block * LANES
                s0_data = pl.reg.load(page_data_0, s0_offset, lanes=LANES)
                s0_keep = pl.reg.compare(s0_data, cut_value, input_full, predicate='gt')
                s0_idx = pl.reg.index_gen(pl.cast(s0_offset + 0 * PAGE, pl.INT32), lanes=LANES, dtype=pl.INT32)
                s0_idx = pl.reg.interpret_cast(s0_idx, dtype=pl.UINT32)
                stream = pl.reg.squeeze_store_step(stream, squeezed_block, s0_idx, s0_keep)
            for s1_block in pl.hardware_loop(n_1 // LANES):
                s1_offset = s1_block * LANES
                s1_data = pl.reg.load(page_data_1, s1_offset, lanes=LANES)
                s1_keep = pl.reg.compare(s1_data, cut_value, input_full, predicate='gt')
                s1_idx = pl.reg.index_gen(pl.cast(s1_offset + 1 * PAGE, pl.INT32), lanes=LANES, dtype=pl.INT32)
                s1_idx = pl.reg.interpret_cast(s1_idx, dtype=pl.UINT32)
                stream = pl.reg.squeeze_store_step(stream, squeezed_block, s1_idx, s1_keep)
            for s2_block in pl.hardware_loop(n_2 // LANES):
                s2_offset = s2_block * LANES
                s2_data = pl.reg.load(page_data_2, s2_offset, lanes=LANES)
                s2_keep = pl.reg.compare(s2_data, cut_value, input_full, predicate='gt')
                s2_idx = pl.reg.index_gen(pl.cast(s2_offset + 2 * PAGE, pl.INT32), lanes=LANES, dtype=pl.INT32)
                s2_idx = pl.reg.interpret_cast(s2_idx, dtype=pl.UINT32)
                stream = pl.reg.squeeze_store_step(stream, squeezed_block, s2_idx, s2_keep)
            for s3_block in pl.hardware_loop(n_3 // LANES):
                s3_offset = s3_block * LANES
                s3_data = pl.reg.load(page_data_3, s3_offset, lanes=LANES)
                s3_keep = pl.reg.compare(s3_data, cut_value, input_full, predicate='gt')
                s3_idx = pl.reg.index_gen(pl.cast(s3_offset + 3 * PAGE, pl.INT32), lanes=LANES, dtype=pl.INT32)
                s3_idx = pl.reg.interpret_cast(s3_idx, dtype=pl.UINT32)
                stream = pl.reg.squeeze_store_step(stream, squeezed_block, s3_idx, s3_keep)
            squeezed_block = pl.reg.squeeze_store_flush(stream, squeezed_block)
        block_lo = pl.cast(0, pl.INDEX)
        block_hi = pl.cast(4 * PAGE, pl.INDEX)
        for block_step in pl.range(14):
            if block_lo < block_hi:
                block_mid = (block_lo + block_hi) >> 1
                block_probe = pl.tile.read(squeezed_block, [block_mid])
                if block_probe == pl.const(4294967295, pl.UINT32):
                    block_hi = block_mid
                else:
                    block_lo = block_mid + 1
        with pl.reg_scope():
            packed_full = pl.reg.full_mask(lanes=LANES)
            position_mask = pl.reg.broadcast(PAGE - 1, lanes=LANES, dtype=pl.UINT32)
            for packed_chunk in pl.hardware_loop((block_lo + LANES - 1) // LANES):
                packed_start = packed_chunk * LANES
                packed_left = block_lo - packed_start
                packed_is_full = pl.cast(packed_left >= LANES, pl.INDEX)
                packed_actual = packed_left - (packed_left - LANES) * packed_is_full
                packed_mask = pl.reg.active_mask(packed_actual, lanes=LANES)
                packed_pos = pl.reg.load(squeezed_block, packed_start, lanes=LANES)
                slot_id = pl.reg.shift_rights(packed_pos, 11, packed_mask)
                page_pos = pl.reg.bitwise_and(packed_pos, position_mask, packed_mask)
                page_pos_i32 = pl.reg.interpret_cast(page_pos, dtype=pl.INT32)
                store_start = pl.cast(source_count + packed_start, pl.INT32)
                store_index = pl.reg.index_gen(store_start, lanes=LANES, dtype=pl.INT32)
                store_index = pl.reg.interpret_cast(store_index, dtype=pl.UINT32)
                select_0 = pl.reg.compares(slot_id, 0, packed_mask, predicate='eq')
                append_0 = pl.reg.gather(page_data_0, page_pos, select_0)
                physical_0 = pl.reg.adds(page_pos_i32, pl.cast(base_0, pl.INT32), packed_full)
                select_1 = pl.reg.compares(slot_id, 1, packed_mask, predicate='eq')
                append_1 = pl.reg.gather(page_data_1, page_pos, select_1)
                physical_1 = pl.reg.adds(page_pos_i32, pl.cast(base_1, pl.INT32), packed_full)
                select_2 = pl.reg.compares(slot_id, 2, packed_mask, predicate='eq')
                append_2 = pl.reg.gather(page_data_2, page_pos, select_2)
                physical_2 = pl.reg.adds(page_pos_i32, pl.cast(base_2, pl.INT32), packed_full)
                select_3 = pl.reg.compares(slot_id, 3, packed_mask, predicate='eq')
                append_3 = pl.reg.gather(page_data_3, page_pos, select_3)
                physical_3 = pl.reg.adds(page_pos_i32, pl.cast(base_3, pl.INT32), packed_full)
                packed_values = append_0
                packed_ids = physical_0
                packed_values = pl.reg.select(select_1, append_1, packed_values)
                packed_ids = pl.reg.select(select_1, physical_1, packed_ids)
                packed_values = pl.reg.select(select_2, append_2, packed_values)
                packed_ids = pl.reg.select(select_2, physical_2, packed_ids)
                packed_values = pl.reg.select(select_3, append_3, packed_values)
                packed_ids = pl.reg.select(select_3, physical_3, packed_ids)
                packed_values_write = pl.reg.scatter(cand_values, store_index, packed_values, packed_mask)
                packed_ids_write = pl.reg.scatter(cand_indices, store_index, packed_ids, packed_mask)
        source_count = source_count + block_lo
        rounded = (source_count + 7) // 8 * 8
        rebuild_now = block == 0 or block == 16 or rounded > OVERFLOW
        if rebuild_now:
            sticky_hist_write = update_histogram(cand_values, source_count, counted, sticky_hist)
            packed, pivot = rebuild(cand_values, source_count, sticky_hist)
            threshold = pl.cast(pivot, pl.INT32)
            with pl.reg_scope():
                materialize_mask = pl.reg.full_mask(lanes=LANES)
                for materialize_block in pl.hardware_loop(K // LANES):
                    materialize_off = materialize_block * LANES
                    materialize_pos = pl.reg.load(packed, materialize_off, lanes=LANES)
                    materialize_pos = pl.reg.interpret_cast(materialize_pos, dtype=pl.UINT32)
                    materialize_value = pl.reg.gather(cand_values, materialize_pos, materialize_mask)
                    materialize_id = pl.reg.gather(cand_indices, materialize_pos, materialize_mask)
                    result_values_write = pl.reg.store(result_values, materialize_off, materialize_value)
                    result_indices_write = pl.reg.store(result_indices, materialize_off, materialize_id)
            with pl.reg_scope():
                for assign_block in pl.hardware_loop(K // LANES):
                    assign_off = assign_block * LANES
                    assign_value = pl.reg.load(result_values, assign_off, lanes=LANES)
                    assign_id = pl.reg.load(result_indices, assign_off, lanes=LANES)
                    assign_value_write = pl.reg.store(cand_values, assign_off, assign_value)
                    assign_id_write = pl.reg.store(cand_indices, assign_off, assign_id)
            source_count = pl.cast(K, pl.INDEX)
            counted = pl.cast(K, pl.INDEX)
    result_values = pl.reshape(result_values, [1, K])
    result_indices = pl.reshape(result_indices, [1, K])
    selected_values = pl.tile.store(result_values, [row, 0], selected_values)
    selected_ids = pl.tile.store(result_indices, [row, 0], selected_ids)
    return selected_values, selected_ids


@pl.jit
def topk(
    logits: pl.Tensor[[ROWS, VOCAB], pl.FP32],
    values: pl.Out[pl.Tensor[[ROWS, K], pl.FP32]],
    ids: pl.Out[pl.Tensor[[ROWS, K], pl.INT32]],
):
    (values, ids), _ = pl.spmd_submit(topk_aiv, logits, values, ids, core_num=ROWS)
    return values, ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--device', type=int, default=0)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--fixture-dir', type=Path, help='Directory with native reference tensors')
    parser.add_argument('--runtime-dir')
    args = parser.parse_args()
    if not args.compile_only and args.fixture_dir is None:
        parser.error("--fixture-dir is required for native-reference validation")
    inp = {}
    ref = {}
    if args.fixture_dir is not None:
        inp = torch.load(args.fixture_dir / "inputs.pt", map_location="cpu", weights_only=True)
        ref = torch.load(args.fixture_dir / "native_outputs.pt", map_location="cpu", weights_only=True)
    specs = [
        TensorSpec('logits', [ROWS, VOCAB], torch.float32, init_value=inp['logits'] if args.fixture_dir is not None else None),
        TensorSpec('values', [ROWS, K], torch.float32),
        TensorSpec('ids', [ROWS, K], torch.int32),
    ]

    def golden(tensors):
        tensors['values'].copy_(ref['values'])
        tensors['ids'].copy_(ref['indices'])

    result = run(
        fn=topk, specs=specs, golden_fn=None if args.fixture_dir is None else golden, compile_only=args.compile_only, runtime_dir=args.runtime_dir,
        a5_default_runtime='host_build_graph', config=dict(backend_type='a5', execution_mode=False, device_id=args.device),
        rtol=0, atol=0,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
    print('ARTIFACT:', result.work_dir, flush=True)


if __name__ == '__main__':
    main()
