# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Streaming radix TopK for target and Markov logits without NaNs.

The merge keeps ties in page visitation order. This opt-in path requires
non-NaN logits because PyPTO cannot issue the native NaN trap here.
"""

import pypto.language as pl

from config import FLASH as M

# model config
VOCAB = M.vocab_size
TOPK = 1024

# tiling
PAGE_TILE = 2048
BLOCK_TILE = 4 * PAGE_TILE
FILTER_TILE = 4096
LANES_TILE = 64
BINS_TILE = 256
CAPACITY_TILE = TOPK + FILTER_TILE + BLOCK_TILE + BINS_TILE


@pl.jit.inline(auto_scope=False)
def _radix_threshold(
    values: pl.Tile[[CAPACITY_TILE], pl.FP32, pl.Mem.Vec],
    length: pl.Scalar[pl.INDEX],
    begin: pl.Scalar[pl.INDEX],
    high_count: pl.Tile[[BINS_TILE], pl.UINT16, pl.Mem.Vec],
    radix_passes: pl.constexpr,
):
    """Find the Kth value by scanning two or four bytes from most to least significant."""
    byte_tile = pl.reinterpret_view(values, pl.UINT8)
    word_tile = pl.reinterpret_view(values, pl.UINT16)
    count = pl.tile.create([3 * BINS_TILE], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    pivot_word = pl.tile.create([LANES_TILE], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    rank_word = pl.tile.create([LANES_TILE], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        # Fill one guarded histogram window. All valid candidates precede the -inf tail.
        padded_start = (length >> 3) * 8
        fill_bits = pl.reg.broadcast(-8388608, lanes=LANES_TILE, dtype=pl.INT32)
        fill_value = pl.reg.interpret_cast(fill_bits, dtype=pl.FP32)
        for part in pl.unroll(BINS_TILE // LANES_TILE):
            _pad = pl.reg.store(values, padded_start + part * LANES_TILE, fill_value)
        pl.reg.mem_bar("VST_VLD")
        first = (begin >> 8) * BINS_TILE
        chunks = (length - first + BINS_TILE - 1) >> 8

        accum = pl.reg.load(high_count, lanes=BINS_TILE)
        update_mask = pl.reg.full_mask(lanes=BINS_TILE)
        update_flip = pl.reg.broadcast(127, lanes=BINS_TILE, dtype=pl.UINT8)
        for update_block in pl.hardware_loop(chunks):
            update_pos = first + update_block * BINS_TILE
            update_off = update_pos * 4
            update_a = pl.reg.load(byte_tile, update_off, lanes=BINS_TILE)
            update_b = pl.reg.load(byte_tile, update_off + BINS_TILE, lanes=BINS_TILE)
            update_c = pl.reg.load(byte_tile, update_off + 2 * BINS_TILE, lanes=BINS_TILE)
            update_d = pl.reg.load(byte_tile, update_off + 3 * BINS_TILE, lanes=BINS_TILE)
            _even_ab, odd_ab = pl.reg.dintlv(update_a, update_b)
            _even_cd, odd_cd = pl.reg.dintlv(update_c, update_d)
            _byte_one, high_byte = pl.reg.dintlv(odd_ab, odd_cd)
            high_signed = pl.reg.interpret_cast(high_byte, dtype=pl.INT8)
            high_nonnegative = pl.reg.compares(high_signed, 0, update_mask, predicate="ge")
            high_digit = pl.reg.bitwise_xor(high_byte, update_flip, high_nonnegative, pmode="merge")
            accum = pl.reg.chist(accum, high_digit, update_mask)
        bins_mask = pl.reg.full_mask(lanes=BINS_TILE)
        accum = pl.reg.minimums(accum, TOPK + 1, bins_mask)
        pl.reg.mem_bar("VLD_VST")
        high_count = pl.reg.store(high_count, 0, accum)
        pl.reg.mem_bar("VST_VLD")

        mask16 = pl.reg.full_mask(lanes=128)
        mask8 = pl.reg.full_mask(lanes=256)
        zero16 = pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16)
        last16 = pl.reg.broadcast(127, lanes=128, dtype=pl.UINT16)
        ff16 = pl.reg.broadcast(255, lanes=128, dtype=pl.UINT16)
        inf16 = pl.reg.broadcast(65535, lanes=128, dtype=pl.UINT16)
        idxlo = pl.reg.index_gen(0, lanes=128, dtype=pl.INT16)
        idxlo = pl.reg.interpret_cast(idxlo, dtype=pl.UINT16)
        idxhi = pl.reg.index_gen(128, lanes=128, dtype=pl.INT16)
        idxhi = pl.reg.interpret_cast(idxhi, dtype=pl.UINT16)
        rank16 = pl.reg.broadcast(TOPK, lanes=128, dtype=pl.UINT16)
        sign_flip = zero16
        flip8 = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT8)
        raw3_16 = zero16
        raw2_16 = zero16
        raw1_16 = zero16
        raw0_16 = zero16
        raw3_byte = flip8
        raw2_byte = flip8
        raw1_byte = flip8
        # LM head logits are BF16-expanded FP32. Both low bytes are zero.
        for step in pl.unroll(radix_passes):
            if step == 0:
                low = pl.reg.load(high_count, 0, lanes=128)
                high = pl.reg.load(high_count, 128, lanes=128)
            else:
                acc = pl.reg.broadcast(0, lanes=BINS_TILE, dtype=pl.UINT16)
                for block in pl.hardware_loop((length + BINS_TILE - 1) >> 8):
                    byte0 = flip8
                    byte1 = flip8
                    if step == 1:
                        # Drop the unused low words before separating the two upper bytes.
                        offset = block * BINS_TILE * 2
                        a = pl.reg.load(word_tile, offset, lanes=128)
                        b = pl.reg.load(word_tile, offset + 128, lanes=128)
                        c = pl.reg.load(word_tile, offset + 256, lanes=128)
                        d = pl.reg.load(word_tile, offset + 384, lanes=128)
                        _pad_ab, upper_ab = pl.reg.dintlv(a, b)
                        _pad_cd, upper_cd = pl.reg.dintlv(c, d)
                        ab = pl.reg.interpret_cast(upper_ab, dtype=pl.UINT8)
                        cd = pl.reg.interpret_cast(upper_cd, dtype=pl.UINT8)
                        byte2, byte3 = pl.reg.dintlv(ab, cd)
                    else:
                        off = block * BINS_TILE * 4
                        aa = pl.reg.load(byte_tile, off, lanes=BINS_TILE)
                        bb = pl.reg.load(byte_tile, off + BINS_TILE, lanes=BINS_TILE)
                        cc = pl.reg.load(byte_tile, off + 2 * BINS_TILE, lanes=BINS_TILE)
                        dd = pl.reg.load(byte_tile, off + 3 * BINS_TILE, lanes=BINS_TILE)
                        even01, odd01 = pl.reg.dintlv(aa, bb)
                        even23, odd23 = pl.reg.dintlv(cc, dd)
                        byte1, byte3 = pl.reg.dintlv(odd01, odd23)
                        byte0, byte2 = pl.reg.dintlv(even01, even23)
                    matched3 = pl.reg.compare(byte3, raw3_byte, mask8, predicate="eq")
                    if step == 1:
                        digit2 = pl.reg.bitwise_xor(byte2, flip8, mask8)
                        acc = pl.reg.chist(acc, digit2, matched3)
                    elif step == 2:
                        matched2 = pl.reg.compare(byte2, raw2_byte, matched3, predicate="eq")
                        digit1 = pl.reg.bitwise_xor(byte1, flip8, mask8)
                        acc = pl.reg.chist(acc, digit1, matched2)
                    else:
                        match2 = pl.reg.compare(byte2, raw2_byte, matched3, predicate="eq")
                        match1 = pl.reg.compare(byte1, raw1_byte, match2, predicate="eq")
                        digit0 = pl.reg.bitwise_xor(byte0, flip8, mask8)
                        acc = pl.reg.chist(acc, digit0, match1)
                ca_write = pl.reg.store(count, (step - 1) * BINS_TILE, acc)
                pl.reg.mem_bar("VST_VLD")
                low = pl.reg.load(count, (step - 1) * BINS_TILE, lanes=128)
                high = pl.reg.load(count, (step - 1) * BINS_TILE + 128, lanes=128)
            sought16 = rank16
            hit_lo = pl.reg.compare(low, sought16, mask16, predicate="ge")
            hit_hi = pl.reg.compare(high, sought16, mask16, predicate="ge")
            buckets_lo = pl.reg.select(hit_lo, idxlo, inf16)
            buckets_hi = pl.reg.select(hit_hi, idxhi, inf16)
            buckets = pl.reg.minimum(buckets_lo, buckets_hi, mask16)
            bucket16 = pl.reg.reduce_min(buckets, mask16)
            bucket16 = pl.reg.group_broadcast(bucket16, lanes=128)
            # Each cumulative histogram is in descending score order. The largest
            # count below the rank is the number in all preceding buckets.
            before_lo = pl.reg.select(hit_lo, zero16, low)
            before_hi = pl.reg.select(hit_hi, zero16, high)
            before = pl.reg.maximum(before_lo, before_hi, mask16)
            above = pl.reg.group_broadcast(pl.reg.reduce_max(before, mask16), lanes=128)
            rank16 = pl.reg.sub(rank16, above, mask16)
            if step == 0:
                negative_bucket = pl.reg.compares(bucket16, 128, mask16, predicate="ge")
                sign_flip = pl.reg.select(negative_bucket, zero16, ff16)
                sign_bytes = pl.reg.interpret_cast(sign_flip, dtype=pl.UINT8)
                flip8, _sign_padding = pl.reg.dintlv(sign_bytes, sign_bytes)
                positive_bits = pl.reg.bitwise_xor(bucket16, last16, mask16)
                raw3_16 = pl.reg.select(negative_bucket, bucket16, positive_bits)
                raw3_bits = pl.reg.interpret_cast(raw3_16, dtype=pl.UINT8)
                raw3_byte, _raw3_padding = pl.reg.dintlv(raw3_bits, raw3_bits)
            else:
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
                    # The first cumulative count reaching K equals K when all ties fit.
                    at_lo = pl.reg.select(hit_lo, low, inf16)
                    at_hi = pl.reg.select(hit_hi, high, inf16)
                    at = pl.reg.minimum(at_lo, at_hi, mask16)
                    through = pl.reg.group_broadcast(pl.reg.reduce_min(at, mask16), lanes=128)
                    keep_all = pl.reg.compare(through, sought16, mask16, predicate="eq")
                    rank16 = pl.reg.select(keep_all, zero16, rank16)
        upper = pl.reg.bitwise_or(pl.reg.shift_lefts(raw3_16, 8, mask16), raw2_16, mask16)
        lower = pl.reg.bitwise_or(pl.reg.shift_lefts(raw1_16, 8, mask16), raw0_16, mask16)
        # Interleave the two halves of the pivot and zero-extend the remaining tie quota.
        packed, _high = pl.reg.intlv(lower, upper)
        quota_bits, _upper_quota = pl.reg.intlv(rank16, zero16)
        threshold = pl.reg.interpret_cast(packed, dtype=pl.INT32)
        quota = pl.reg.interpret_cast(quota_bits, dtype=pl.INT32)
        pivot_word = pl.reg.store(pivot_word, 0, threshold)
        rank_word = pl.reg.store(rank_word, 0, quota)
    return pivot_word, rank_word


@pl.jit.inline(auto_scope=False)
def _keep_candidates(
    values: pl.Tile[[CAPACITY_TILE], pl.FP32, pl.Mem.Vec],
    ids: pl.Tile[[CAPACITY_TILE], pl.INT32, pl.Mem.Vec],
    length: pl.Scalar[pl.INDEX],
    pivot_word: pl.Tile[[LANES_TILE], pl.INT32, pl.Mem.Vec],
    rank_word: pl.Tile[[LANES_TILE], pl.INT32, pl.Mem.Vec],
    keep_all: pl.constexpr,
):
    positions = pl.tile.create([TOPK], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=LANES_TILE)
        threshold = pl.reg.load(pivot_word, 0, lanes=LANES_TILE)
        negative = pl.reg.compares(threshold, 0, full, predicate="lt")
        flip = pl.reg.broadcast(2147483647, negative, lanes=LANES_TILE, dtype=pl.INT32)
        limit = pl.reg.bitwise_xor(threshold, flip, full)
        quota = pl.reg.load(rank_word, 0, lanes=LANES_TILE)
        zero = pl.reg.broadcast(0, lanes=LANES_TILE, dtype=pl.INT32)
        stream = pl.reg.squeeze_store_init(positions)
        chunks = (length + LANES_TILE - 1) >> 6
        indices = pl.reg.index_gen(0, lanes=LANES_TILE, dtype=pl.INT32)
        if keep_all:
            for chunk, (state, index) in pl.range(chunks, init_values=(stream, indices)):
                off = chunk * LANES_TILE
                active = pl.reg.compares(index, pl.cast(length, pl.INT32), full, predicate="lt")
                data = pl.reg.load(values, off, lanes=LANES_TILE)
                bits = pl.reg.interpret_cast(data, dtype=pl.INT32)
                key = pl.reg.bitwise_xor(bits, flip, active)
                keep = pl.reg.compare(key, limit, active, predicate="ge")
                pos = pl.reg.interpret_cast(index, dtype=pl.UINT32)
                updated = pl.reg.squeeze_store_step(state, positions, pos, keep)
                next_index = pl.reg.adds(index, LANES_TILE, full)
                done, _last_index = pl.yield_(updated, next_index)
        else:
            for chunk, (state, seen, index) in pl.range(chunks, init_values=(stream, zero, indices)):
                off = chunk * LANES_TILE
                # The radix scan pads through this vector with -inf. Even if -inf is
                # the pivot, the first K winners precede any trailing padding.
                data = pl.reg.load(values, off, lanes=LANES_TILE)
                bits = pl.reg.interpret_cast(data, dtype=pl.INT32)
                equal = pl.reg.compare(bits, threshold, full, predicate="eq")
                key = pl.reg.bitwise_xor(bits, flip, full)
                greater = pl.reg.compare(key, limit, full, predicate="gt")
                prefix = pl.reg.mask_prefix_sum(equal)
                increment = pl.reg.broadcast(1, equal, lanes=LANES_TILE, dtype=pl.INT32)
                local_count = pl.reg.add(prefix, increment, full)
                # Broadcast the local count independently of the previous block.
                # Only one vector add now carries the tie count across iterations.
                ties = pl.reg.duplicate_highest(local_count)
                next_seen = pl.reg.add(seen, ties, full)
                before = pl.reg.add(seen, prefix, full)
                take_tie = pl.reg.compare(quota, before, equal, predicate="gt")
                keep = pl.reg.mask_or(greater, take_tie, full)
                pos = pl.reg.interpret_cast(index, dtype=pl.UINT32)
                updated = pl.reg.squeeze_store_step(state, positions, pos, keep)
                next_index = pl.reg.adds(index, LANES_TILE, full)
                done, _seen, _last_index = pl.yield_(updated, next_seen, next_index)
        selected = pl.reg.squeeze_store_flush(done, positions)
        pl.reg.mem_bar("VST_VLD")
        # Positions increase monotonically, so every read precedes its in-place overwrite.
        for vec in pl.hardware_loop(TOPK // LANES_TILE):
            start = vec * LANES_TILE
            selected_pos = pl.reg.load(selected, start, lanes=LANES_TILE)
            selected_val = pl.reg.gather(values, selected_pos, full)
            selected_id = pl.reg.gather(ids, selected_pos, full)
            _values = pl.reg.store(values, start, selected_val)
            _ids = pl.reg.store(ids, start, selected_id)
    return values, ids


@pl.jit.inline(auto_scope=False)
def _select_candidates(
    values: pl.Tile[[CAPACITY_TILE], pl.FP32, pl.Mem.Vec],
    ids: pl.Tile[[CAPACITY_TILE], pl.INT32, pl.Mem.Vec],
    length: pl.Scalar[pl.INDEX],
    begin: pl.Scalar[pl.INDEX],
    high_count: pl.Tile[[BINS_TILE], pl.UINT16, pl.Mem.Vec],
    radix_passes: pl.constexpr,
):
    """Keep all larger values and the first remaining ties in visitation order."""
    pivot_word, rank_word = _radix_threshold(values, length, begin, high_count, radix_passes)
    if radix_passes == 2:
        # Two passes leave the exact quota, including when every tie fits.
        values, ids = _keep_candidates(values, ids, length, pivot_word, rank_word, False)
    elif pl.tile.read(rank_word, [0]) == 0:
        values, ids = _keep_candidates(values, ids, length, pivot_word, rank_word, True)
    else:
        values, ids = _keep_candidates(values, ids, length, pivot_word, rank_word, False)
    return pivot_word


@pl.jit.inline(auto_scope=False)
def _append_block(
    stage: pl.Tile[[BLOCK_TILE], pl.FP32, pl.Mem.Vec],
    delta0: pl.Scalar[pl.INT32],
    delta1: pl.Scalar[pl.INT32],
    delta2: pl.Scalar[pl.INT32],
    delta3: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INDEX],
    threshold: pl.Scalar[pl.INT32],
    values: pl.Tile[[CAPACITY_TILE], pl.FP32, pl.Mem.Vec],
    ids: pl.Tile[[CAPACITY_TILE], pl.INT32, pl.Mem.Vec],
    length: pl.Scalar[pl.INDEX],
    radix_passes: pl.constexpr,
):
    """Squeeze local positions, then replace them with global token IDs."""
    status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    if radix_passes == 2:
        positions = pl.tile.create([BLOCK_TILE], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
        words = pl.reinterpret_view(stage, pl.INT16)
        # The scan uses numeric greater-than, which treats both zeros equally.
        cut_word = threshold
        if threshold == -2147483648:
            cut_word = pl.cast(0, pl.INT32)
    else:
        positions = pl.reinterpret_view(ids, pl.UINT32)
    with pl.reg_scope(auto_sync=False):
        if radix_passes == 2:
            # Compare only the upper half of each BF16-expanded logit. A negative
            # cutoff reverses the magnitude bits and preserves the sign bit.
            mask = pl.reg.full_mask(lanes=128)
            cut = pl.reg.broadcast(pl.cast(cut_word >> 16, pl.INT16), lanes=128, dtype=pl.INT16)
            negative = pl.reg.compares(cut, 0, mask, predicate="lt")
            flip = pl.reg.broadcast(32767, negative, lanes=128, dtype=pl.INT16)
            limit = pl.reg.bitwise_xor(cut, flip, mask)
            stream = pl.reg.squeeze_store_init(positions)
            indices = pl.reg.index_gen(0, lanes=128, dtype=pl.INT16)
            odd = pl.reg.adds(pl.reg.add(indices, indices, mask), 1, mask)
            offsets = pl.reg.interpret_cast(odd, dtype=pl.UINT16)
            for chunk, (state, index) in pl.range(count >> 7, init_values=(stream, indices)):
                off = chunk * 256
                high = pl.reg.gather(words, offsets, mask, off)
                key = pl.reg.bitwise_xor(high, flip, mask)
                keep = pl.reg.compare(key, limit, mask, predicate="gt")
                pos = pl.reg.interpret_cast(index, dtype=pl.UINT16)
                updated = pl.reg.squeeze_store_step(state, positions, pos, keep)
                done, _last = pl.yield_(updated, pl.reg.adds(index, 128, mask))
        else:
            bits = pl.reg.broadcast(threshold, lanes=LANES_TILE, dtype=pl.INT32)
            cut = pl.reg.interpret_cast(bits, dtype=pl.FP32)
            stream = pl.reg.squeeze_store_init(positions, offset=length)
            indices = pl.reg.index_gen(0, lanes=LANES_TILE, dtype=pl.INT32)
            for chunk, (state, index) in pl.range(count >> 6, init_values=(stream, indices)):
                start = chunk * LANES_TILE
                data = pl.reg.load(stage, start, lanes=LANES_TILE)
                full = pl.reg.full_mask(lanes=LANES_TILE)
                keep = pl.reg.compare(data, cut, full, predicate="gt")
                pos = pl.reg.interpret_cast(index, dtype=pl.UINT32)
                updated = pl.reg.squeeze_store_step(state, positions, pos, keep)
                done, _last = pl.yield_(updated, pl.reg.adds(index, LANES_TILE, full))
        selected = pl.reg.squeeze_store_flush(done, positions)
        pl.reg.mem_bar("VST_VLD")
        status = pl.reg.squeeze_store_status(selected, status)
        pl.reg.mem_bar("VST_LD")
        # The squeeze count is in bytes. Gather directly from the four staged pages.
        nbytes = pl.tile.read(status, [0])
        if radix_passes == 2:
            size = pl.cast(nbytes, pl.INDEX) >> 1
        else:
            size = pl.cast(nbytes, pl.INDEX) >> 2
        all_lanes = pl.reg.full_mask(lanes=LANES_TILE)
        page0 = pl.reg.broadcast(delta0, lanes=LANES_TILE, dtype=pl.INT32)
        page1 = pl.reg.broadcast(delta1, lanes=LANES_TILE, dtype=pl.INT32)
        page2 = pl.reg.broadcast(delta2, lanes=LANES_TILE, dtype=pl.INT32)
        page3 = pl.reg.broadcast(delta3, lanes=LANES_TILE, dtype=pl.INT32)
        padding = pl.reg.broadcast(-8388608, lanes=LANES_TILE, dtype=pl.INT32)
        minus_inf = pl.reg.interpret_cast(padding, dtype=pl.FP32)
        if radix_passes == 2:
            # Gather into even halfwords. Masked odd halfwords are zero, so each
            # pair holds one zero-extended 32-bit index for the score gather.
            slots = pl.reg.index_gen(0, lanes=LANES_TILE, dtype=pl.INT32)
            pick = pl.reg.interpret_cast(slots, dtype=pl.UINT16)
            positive = pl.reg.adds(slots, 1, all_lanes)
            even = pl.reg.compares(pl.reg.interpret_cast(positive, dtype=pl.UINT16), 0, mask, predicate="gt")
        for vec in pl.hardware_loop((size + LANES_TILE - 1) >> 6):
            off = vec * LANES_TILE
            lane = pl.reg.index_gen(pl.cast(off, pl.INT32), lanes=LANES_TILE, dtype=pl.INT32)
            active = pl.reg.compares(lane, pl.cast(size, pl.INT32), all_lanes, predicate="lt")
            dest = length + off
            if radix_passes == 2:
                remaining = pl.cast(size - off, pl.UINT16)
                valid = pl.reg.compares(pick, remaining, even, predicate="lt")
                packed = pl.reg.gather(selected, pick, valid, off)
                current = pl.reg.interpret_cast(packed, dtype=pl.UINT32)
            else:
                current = pl.reg.load(selected, dest, lanes=LANES_TILE)
            score = pl.reg.gather(stage, current, active)
            kept = pl.reg.select(active, score, minus_inf)
            pos32 = pl.reg.interpret_cast(current, dtype=pl.INT32)
            first_half = pl.reg.compares(pos32, 2 * PAGE_TILE, active, predicate="lt")
            first_page = pl.reg.compares(pos32, PAGE_TILE, active, predicate="lt")
            third_page = pl.reg.compares(pos32, 3 * PAGE_TILE, active, predicate="lt")
            first_delta = pl.reg.select(first_page, page0, page1)
            second_delta = pl.reg.select(third_page, page2, page3)
            delta = pl.reg.select(first_half, first_delta, second_delta)
            token = pl.reg.add(delta, pos32, active)
            # CAPACITY_TILE reserves a full histogram window after the last valid element.
            _values = pl.reg.store(values, dest, kept)
            _ids = pl.reg.store(ids, dest, token)
    return status


@pl.jit.inline(auto_scope=False)
def _prefetch_pages(
    stage: pl.Tile[[1, BLOCK_TILE], pl.FP32, pl.Mem.Vec],
    logits: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    start: pl.Scalar[pl.INDEX],
    first: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
):
    """Load four shuffled pages and retain their token deltas in scalar registers."""
    size = (width + PAGE_TILE - 1) // PAGE_TILE - 2
    stride = (size - (65537 * 65521) % size) % size
    d0 = pl.cast(0, pl.INT32)
    d1 = pl.cast(0, pl.INT32)
    d2 = pl.cast(0, pl.INT32)
    d3 = pl.cast(0, pl.INT32)
    for slot in pl.unroll(4):
        logical = pl.cast(first, pl.UINT32) + pl.cast(slot * stride, pl.UINT32)
        page_id = logical % pl.cast(size, pl.UINT32)
        base = start + pl.cast(page_id, pl.INDEX) * PAGE_TILE
        stage = pl.tile.gather_row(
            stage, logits, [0, slot * PAGE_TILE], [row, base], [1, PAGE_TILE],
            cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
        )
        if slot == 0:
            d0 = pl.cast(base, pl.INT32)
        elif slot == 1:
            d1 = pl.cast(base - PAGE_TILE, pl.INT32)
        elif slot == 2:
            d2 = pl.cast(base - 2 * PAGE_TILE, pl.INT32)
        else:
            d3 = pl.cast(base - 3 * PAGE_TILE, pl.INT32)
    return stage, d0, d1, d2, d3


@pl.jit.inline(auto_scope=False)
def _scan_block(
    read: pl.Tile[[1, BLOCK_TILE], pl.FP32, pl.Mem.Vec],
    write: pl.Tile[[1, BLOCK_TILE], pl.FP32, pl.Mem.Vec],
    logits: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    start: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
    base_page: pl.Scalar[pl.INDEX],
    next_block: pl.Scalar[pl.INDEX],
    d0: pl.Scalar[pl.INT32],
    d1: pl.Scalar[pl.INT32],
    d2: pl.Scalar[pl.INT32],
    d3: pl.Scalar[pl.INT32],
    threshold: pl.Scalar[pl.INT32],
    values: pl.Tile[[CAPACITY_TILE], pl.FP32, pl.Mem.Vec],
    ids: pl.Tile[[CAPACITY_TILE], pl.INT32, pl.Mem.Vec],
    length: pl.Scalar[pl.INDEX],
    radix_passes: pl.constexpr,
):
    """Overlap the next four page loads with filtering the current block."""
    pages = (width + PAGE_TILE - 1) // PAGE_TILE
    blocks = pages // 4
    size = pages - 2
    stride = (size - (65537 * 65521) % size) % size
    tail = (width - PAGE_TILE + 127) // 128 * 128
    n0 = d0
    n1 = d1
    n2 = d2
    n3 = d3
    data = pl.reshape(read, [BLOCK_TILE])
    count = pl.cast(BLOCK_TILE, pl.INDEX)
    if next_block == blocks:
        count = pl.cast(tail - size * PAGE_TILE, pl.INDEX)
    status = _append_block(data, d0, d1, d2, d3, count, threshold, values, ids, length, radix_passes)
    if next_block < blocks - 1:
        next_page = base_page + (next_block * 4 + 2) * stride
        write, n0, n1, n2, n3 = _prefetch_pages(
            write, logits, row, start, next_page, width,
        )
    elif next_block == blocks - 1:
        base = start + size * PAGE_TILE
        write = pl.tile.gather_row(
            write, logits, [0, 0], [row, base], [1, PAGE_TILE],
            valid_shape=[1, tail - size * PAGE_TILE], cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
        )
        n0 = pl.cast(base, pl.INT32)
    # Read the vector result only after issuing the independent transfers.
    if radix_passes == 2:
        appended = pl.cast(pl.tile.read(status, [0]), pl.INDEX) >> 1
    else:
        appended = pl.cast(pl.tile.read(status, [0]), pl.INDEX) >> 2
    length = length + ((appended + 7) >> 3) * 8
    return length, n0, n1, n2, n3


@pl.jit.inline(auto_scope=False)
def _topk_row(
    logits: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    start: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
    radix_passes: pl.constexpr,
    seed_word: pl.Scalar[pl.INT32],
):
    """Visit three seed pages, then scan four pages per block using a running threshold."""
    pages = (width + PAGE_TILE - 1) // PAGE_TILE
    size = pages - 2
    tail = (width - PAGE_TILE + 127) // 128 * 128
    first = seed_word ^ width
    seed0 = pl.cast(first & 65535, pl.INDEX)
    seed1 = pl.cast((first >> 16) & 65535, pl.INDEX) % size
    values = pl.tile.create([CAPACITY_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    ids = pl.tile.create([CAPACITY_TILE], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    histogram = pl.tile.full([BINS_TILE], pl.UINT16, 0)
    # The two multiplications and reflection compose into one page permutation.
    base_page = ((size + seed1 - seed0 % size) * (65521 % size) + seed1) % size
    stride = (size - (65537 * 65521) % size) % size
    # Three warmup pages and one short final page leave full four-page blocks.
    # All supported vocabulary shards have a multiple of eight pages.
    blocks = pages // 4
    warmup = pl.reshape(values, [1, CAPACITY_TILE])
    first_id = pl.cast(0, pl.INT32)
    second_id = pl.cast(0, pl.INT32)
    last_id = pl.cast(0, pl.INT32)
    for slot in pl.unroll(3):
        if slot == 2:
            base = start + tail
            valid = width - tail
        else:
            base = start + ((base_page + slot * stride) % size) * PAGE_TILE
            valid = PAGE_TILE
        warmup = pl.tile.gather_row(
            warmup, logits, [0, slot * PAGE_TILE], [row, base], [1, PAGE_TILE],
            valid_shape=[1, valid], cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
        )
        if slot == 0:
            first_id = pl.cast(base, pl.INT32)
        elif slot == 1:
            second_id = pl.cast(base, pl.INT32)
        else:
            last_id = pl.cast(base, pl.INT32)
    values = pl.reshape(warmup, [CAPACITY_TILE])
    initial = 2 * PAGE_TILE + width - tail
    stage_a = pl.tile.create([1, BLOCK_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    stage_b = pl.tile.create([1, BLOCK_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    if radix_passes == 2:
        d0 = pl.cast(0, pl.INT32)
        d1 = pl.cast(0, pl.INT32)
        d2 = pl.cast(0, pl.INT32)
        d3 = pl.cast(0, pl.INT32)
    else:
        stage_a, d0, d1, d2, d3 = _prefetch_pages(
            stage_a, logits, row, start, base_page + 2 * stride, width,
        )
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=LANES_TILE)
        for page in pl.unroll(3):
            if page == 0:
                offset = first_id
            elif page == 1:
                offset = second_id
            else:
                offset = last_id
            index = pl.reg.index_gen(offset, lanes=LANES_TILE, dtype=pl.INT32)
            for vec in pl.hardware_loop(PAGE_TILE // LANES_TILE):
                _id = pl.reg.store(ids, page * PAGE_TILE + vec * LANES_TILE, index)
                index = pl.reg.adds(index, LANES_TILE, full)
    length = pl.cast(initial, pl.INDEX)
    counted = pl.cast(0, pl.INDEX)
    threshold = pl.cast(0, pl.INT32)
    # Iteration zero selects the seed pages. Sharing one selection site
    # across warmup and both buffers avoids duplicating the radix kernels.
    for next_block in pl.range(blocks + 1):
        if next_block != 0:
            if (next_block & 1) == 1:
                length, n0, n1, n2, n3 = _scan_block(
                    stage_a, stage_b, logits, row, start, width, base_page, next_block,
                    d0, d1, d2, d3, threshold, values, ids, length, radix_passes,
                )
            else:
                length, n0, n1, n2, n3 = _scan_block(
                    stage_b, stage_a, logits, row, start, width, base_page, next_block,
                    d0, d1, d2, d3, threshold, values, ids, length, radix_passes,
                )
            d0 = n0
            d1 = n1
            d2 = n2
            d3 = n3
        if next_block == 0 or next_block == blocks or length > TOPK + FILTER_TILE:
            pivot = _select_candidates(values, ids, length, counted, histogram, radix_passes)
            if radix_passes == 2:
                # Read the first four pages while the vector unit selects the seed winners.
                if next_block == 0:
                    _first, d0, d1, d2, d3 = _prefetch_pages(
                        stage_a, logits, row, start, base_page + 2 * stride, width,
                    )
            threshold = pl.tile.read(pivot, [0])
            length = pl.cast(TOPK, pl.INDEX)
            counted = pl.cast(TOPK, pl.INDEX)
    winners = pl.reshape(pl.tile.slice(pl.reshape(values, [1, CAPACITY_TILE]), [1, TOPK], [0, 0]), [TOPK])
    tokens = pl.reshape(pl.tile.slice(pl.reshape(ids, [1, CAPACITY_TILE]), [1, TOPK], [0, 0]), [TOPK])
    return winners, tokens


@pl.jit.inline(auto_scope=False)
def topk_row(
    logits: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    start: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
):
    seed = pl.tile.load(logits, [row, start], [1, 8], target_memory=pl.Mem.Vec)
    word = pl.tile.read(pl.reinterpret_view(seed, pl.INT32), [0, 0])
    return _topk_row(logits, row, start, width, 4, word)


@pl.jit.inline(auto_scope=False)
def merge_topk(
    shard_vals: pl.Tensor,
    shard_ids: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    shards: pl.constexpr,
):
    """Rebuild a single candidate list from the shard winners in shard order."""
    raw_values = pl.tile.create([1, CAPACITY_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    raw_ids = pl.tile.create([1, CAPACITY_TILE], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    for shard in pl.range(shards):
        src = row * shards + shard
        raw_values = pl.tile.gather_row(raw_values, shard_vals, [0, shard * TOPK], [src, 0], [1, TOPK])
        raw_ids = pl.tile.gather_row(raw_ids, shard_ids, [0, shard * TOPK], [src, 0], [1, TOPK])
    values = pl.reshape(raw_values, [CAPACITY_TILE])
    ids = pl.reshape(raw_ids, [CAPACITY_TILE])
    histogram = pl.tile.full([BINS_TILE], pl.UINT16, 0)
    count = pl.cast(shards * TOPK, pl.INDEX)
    pivot_word = _select_candidates(values, ids, count, pl.cast(0, pl.INDEX), histogram, 4)
    _pivot = pl.tile.read(pivot_word, [0])
    winners = pl.reshape(pl.tile.slice(pl.reshape(values, [1, CAPACITY_TILE]), [1, TOPK], [0, 0]), [TOPK])
    tokens = pl.reshape(pl.tile.slice(pl.reshape(ids, [1, CAPACITY_TILE]), [1, TOPK], [0, 0]), [TOPK])
    return winners, tokens


@pl.jit.inline(auto_scope=False)
def _sample_topk(
    logits: pl.Tensor,
    values: pl.Out[pl.Tensor],
    ids: pl.Out[pl.Tensor],
    radix_passes: pl.constexpr,
):
    """Select the largest 1,024 logits for each non-NaN input row."""
    workers = pl.tile.get_block_num()
    rows = pl.tensor.dim(logits, 0)
    worker = pl.tile.get_block_idx()
    if radix_passes == 2:
        # Load each worker's first seed and prefetch the next one before scanning the current row.
        seed = pl.tile.load(logits, [worker, 0], [1, 8], target_memory=pl.Mem.Vec)
    for row in pl.range(worker, rows, workers):
        if radix_passes == 2:
            word = pl.tile.read(pl.reinterpret_view(seed, pl.INT32), [0, 0])
            if row + workers < rows:
                _prefetched = pl.tile.gather_row(seed, logits, [0, 0], [row + workers, 0], [1, 8])
            winners, tokens = _topk_row(logits, row, pl.cast(0, pl.INDEX), VOCAB, 2, word)
        else:
            winners, tokens = topk_row(logits, row, pl.cast(0, pl.INDEX), VOCAB)
        values = pl.tile.store(pl.reshape(winners, [1, TOPK]), [row, 0], values)
        ids = pl.tile.store(pl.reshape(tokens, [1, TOPK]), [row, 0], ids)
    return values, ids


@pl.jit.aiv
def sample_topk(
    logits: pl.Tensor,
    values: pl.Out[pl.Tensor],
    ids: pl.Out[pl.Tensor],
):
    return _sample_topk(logits, values, ids, 4)


@pl.jit.aiv
def sample_lm_head_topk(
    logits: pl.Tensor,
    values: pl.Out[pl.Tensor],
    ids: pl.Out[pl.Tensor],
):
    """Select from BF16-expanded LM head logits and zero-filled inactive rows."""
    return _sample_topk(logits, values, ids, 2)
