# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Greedy, stochastic, and rejection sampling for DeepSeek-V4.1 logits.

Target and Markov TopK require logits without NaNs and retain cutoff
ties in page visitation order.
"""

import sys

import pypto.language as pl

import config as model_config
from config import DECODE_BATCH, DECODE_MAX_TOKENS, DECODE_SEQ, DSPARK_QUERY_WIDTH
from config import FLASH as M


def _parse_int_argv(name, default=None):
    for i, tok in enumerate(sys.argv):
        if tok == name and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if tok.startswith(f"{name}="):
            return int(tok.split("=", 1)[1])
    return default


# model config
# Shared callers with a different model configuration keep real verification.
SYNTHETIC_K5 = getattr(model_config, "DSPARK_SYNTHETIC_K5", False)
VOCAB = M.vocab_size
SAMPLED_IDS_PAD = 8

# Standalone validation shape.
if __name__ == "__main__":
    SAMPLE_ROWS = _parse_int_argv("--rows", DECODE_MAX_TOKENS)
    if SAMPLE_ROWS <= 0:
        raise SystemExit(f"--rows must be positive, got {SAMPLE_ROWS}")
else:
    SAMPLE_ROWS = DECODE_MAX_TOKENS

# Sampling parameter normalization on the host.
SAMPLING_EPS = 1e-5

# Compact MTP pool; slot 0 is reserved for bonus and padding rows.
COMPACT_TOPK = 1024
COMPACT_POOL_SLOTS = max(65, DECODE_BATCH + 1)
COMPACT_POOL_ROWS = COMPACT_POOL_SLOTS * DSPARK_QUERY_WIDTH

# Compact target sampling geometry.
COMPACT_REQUEST_TILE = 8
# The INT8 verification mask needs 32-byte rows. Stores trim the padded lanes.
COMPACT_ROW_TILE = (COMPACT_REQUEST_TILE * DECODE_SEQ + 31) // 32 * 32
COMPACT_ROWS = DECODE_BATCH * DECODE_SEQ
COMPACT_LANES_TILE = 64
COMPACT_SEARCH_ROUNDS = 16
COMPACT_MIN_PROB = 2.0**-32
COMPACT_NEG_INF = float("-inf")
COMPACT_SCALE = 2147483648.0
COMPACT_LOOKUP_THREADS = 64

# Streaming radix TopK for target and Markov logits.
PAGE_TILE = 2048
BLOCK_TILE = 4 * PAGE_TILE
FILTER_TILE = 4096
BINS_TILE = 256
CAPACITY_TILE = COMPACT_TOPK + FILTER_TILE + BLOCK_TILE + BINS_TILE

# Remap one of three vocabulary bands at a time.
VOCAB_TILE = ((VOCAB + 3 * COMPACT_LANES_TILE - 1) // (3 * COMPACT_LANES_TILE)) * COMPACT_LANES_TILE
REMAP_MISSING = 0xFFFFFFFF  # UINT32 max becomes -1 when read as INT32.
REMAP_LOAD_POLICY = pl.CachePolicy.NORMAL_FIRST_VICTIM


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
    pivot_word = pl.tile.create([COMPACT_LANES_TILE], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    rank_word = pl.tile.create([COMPACT_LANES_TILE], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        # Fill one guarded histogram window. All valid candidates precede the -inf tail.
        padded_start = (length >> 3) * 8
        fill_bits = pl.reg.broadcast(-8388608, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        fill_value = pl.reg.interpret_cast(fill_bits, dtype=pl.FP32)
        for part in pl.unroll(BINS_TILE // COMPACT_LANES_TILE):
            _pad = pl.reg.store(values, padded_start + part * COMPACT_LANES_TILE, fill_value)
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
        accum = pl.reg.minimums(accum, COMPACT_TOPK + 1, bins_mask)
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
        rank16 = pl.reg.broadcast(COMPACT_TOPK, lanes=128, dtype=pl.UINT16)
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
    pivot_word: pl.Tile[[COMPACT_LANES_TILE], pl.INT32, pl.Mem.Vec],
    rank_word: pl.Tile[[COMPACT_LANES_TILE], pl.INT32, pl.Mem.Vec],
    keep_all: pl.constexpr,
):
    positions = pl.tile.create([COMPACT_TOPK], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
        threshold = pl.reg.load(pivot_word, 0, lanes=COMPACT_LANES_TILE)
        negative = pl.reg.compares(threshold, 0, full, predicate="lt")
        flip = pl.reg.broadcast(2147483647, negative, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        limit = pl.reg.bitwise_xor(threshold, flip, full)
        quota = pl.reg.load(rank_word, 0, lanes=COMPACT_LANES_TILE)
        zero = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        stream = pl.reg.squeeze_store_init(positions)
        chunks = (length + COMPACT_LANES_TILE - 1) >> 6
        indices = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        if keep_all:
            for chunk, (state, index) in pl.range(chunks, init_values=(stream, indices)):
                off = chunk * COMPACT_LANES_TILE
                active = pl.reg.compares(index, pl.cast(length, pl.INT32), full, predicate="lt")
                data = pl.reg.load(values, off, lanes=COMPACT_LANES_TILE)
                bits = pl.reg.interpret_cast(data, dtype=pl.INT32)
                key = pl.reg.bitwise_xor(bits, flip, active)
                keep = pl.reg.compare(key, limit, active, predicate="ge")
                pos = pl.reg.interpret_cast(index, dtype=pl.UINT32)
                updated = pl.reg.squeeze_store_step(state, positions, pos, keep)
                next_index = pl.reg.adds(index, COMPACT_LANES_TILE, full)
                done, _last_index = pl.yield_(updated, next_index)
        else:
            for chunk, (state, seen, index) in pl.range(chunks, init_values=(stream, zero, indices)):
                off = chunk * COMPACT_LANES_TILE
                # The radix scan pads through this vector with -inf. Even if -inf is
                # the pivot, the first K winners precede any trailing padding.
                data = pl.reg.load(values, off, lanes=COMPACT_LANES_TILE)
                bits = pl.reg.interpret_cast(data, dtype=pl.INT32)
                equal = pl.reg.compare(bits, threshold, full, predicate="eq")
                key = pl.reg.bitwise_xor(bits, flip, full)
                greater = pl.reg.compare(key, limit, full, predicate="gt")
                prefix = pl.reg.mask_prefix_sum(equal)
                increment = pl.reg.broadcast(1, equal, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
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
                next_index = pl.reg.adds(index, COMPACT_LANES_TILE, full)
                done, _seen, _last_index = pl.yield_(updated, next_seen, next_index)
        selected = pl.reg.squeeze_store_flush(done, positions)
        pl.reg.mem_bar("VST_VLD")
        # Positions increase monotonically, so every read precedes its in-place overwrite.
        for vec in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
            start = vec * COMPACT_LANES_TILE
            selected_pos = pl.reg.load(selected, start, lanes=COMPACT_LANES_TILE)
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
            bits = pl.reg.broadcast(threshold, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            cut = pl.reg.interpret_cast(bits, dtype=pl.FP32)
            stream = pl.reg.squeeze_store_init(positions, offset=length)
            indices = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            for chunk, (state, index) in pl.range(count >> 6, init_values=(stream, indices)):
                start = chunk * COMPACT_LANES_TILE
                data = pl.reg.load(stage, start, lanes=COMPACT_LANES_TILE)
                full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                keep = pl.reg.compare(data, cut, full, predicate="gt")
                pos = pl.reg.interpret_cast(index, dtype=pl.UINT32)
                updated = pl.reg.squeeze_store_step(state, positions, pos, keep)
                done, _last = pl.yield_(updated, pl.reg.adds(index, COMPACT_LANES_TILE, full))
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
        all_lanes = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
        page0 = pl.reg.broadcast(delta0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        page1 = pl.reg.broadcast(delta1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        page2 = pl.reg.broadcast(delta2, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        page3 = pl.reg.broadcast(delta3, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        padding = pl.reg.broadcast(-8388608, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        minus_inf = pl.reg.interpret_cast(padding, dtype=pl.FP32)
        if radix_passes == 2:
            # Gather into even halfwords. Masked odd halfwords are zero, so each
            # pair holds one zero-extended 32-bit index for the score gather.
            slots = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            pick = pl.reg.interpret_cast(slots, dtype=pl.UINT16)
            positive = pl.reg.adds(slots, 1, all_lanes)
            even = pl.reg.compares(pl.reg.interpret_cast(positive, dtype=pl.UINT16), 0, mask, predicate="gt")
        for vec in pl.hardware_loop((size + COMPACT_LANES_TILE - 1) >> 6):
            off = vec * COMPACT_LANES_TILE
            lane = pl.reg.index_gen(pl.cast(off, pl.INT32), lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            active = pl.reg.compares(lane, pl.cast(size, pl.INT32), all_lanes, predicate="lt")
            dest = length + off
            if radix_passes == 2:
                remaining = pl.cast(size - off, pl.UINT16)
                valid = pl.reg.compares(pick, remaining, even, predicate="lt")
                packed = pl.reg.gather(selected, pick, valid, off)
                current = pl.reg.interpret_cast(packed, dtype=pl.UINT32)
            else:
                current = pl.reg.load(selected, dest, lanes=COMPACT_LANES_TILE)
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
        full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
        for page in pl.unroll(3):
            if page == 0:
                offset = first_id
            elif page == 1:
                offset = second_id
            else:
                offset = last_id
            index = pl.reg.index_gen(offset, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            for vec in pl.hardware_loop(PAGE_TILE // COMPACT_LANES_TILE):
                _id = pl.reg.store(ids, page * PAGE_TILE + vec * COMPACT_LANES_TILE, index)
                index = pl.reg.adds(index, COMPACT_LANES_TILE, full)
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
        if next_block == 0 or next_block == blocks or length > COMPACT_TOPK + FILTER_TILE:
            pivot = _select_candidates(values, ids, length, counted, histogram, radix_passes)
            if radix_passes == 2:
                # Read the first four pages while the vector unit selects the seed winners.
                if next_block == 0:
                    _first, d0, d1, d2, d3 = _prefetch_pages(
                        stage_a, logits, row, start, base_page + 2 * stride, width,
                    )
            threshold = pl.tile.read(pivot, [0])
            length = pl.cast(COMPACT_TOPK, pl.INDEX)
            counted = pl.cast(COMPACT_TOPK, pl.INDEX)
    winners = pl.reshape(pl.tile.slice(pl.reshape(values, [1, CAPACITY_TILE]), [1, COMPACT_TOPK], [0, 0]), [COMPACT_TOPK])
    tokens = pl.reshape(pl.tile.slice(pl.reshape(ids, [1, CAPACITY_TILE]), [1, COMPACT_TOPK], [0, 0]), [COMPACT_TOPK])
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
        raw_values = pl.tile.gather_row(raw_values, shard_vals, [0, shard * COMPACT_TOPK], [src, 0], [1, COMPACT_TOPK])
        raw_ids = pl.tile.gather_row(raw_ids, shard_ids, [0, shard * COMPACT_TOPK], [src, 0], [1, COMPACT_TOPK])
    values = pl.reshape(raw_values, [CAPACITY_TILE])
    ids = pl.reshape(raw_ids, [CAPACITY_TILE])
    histogram = pl.tile.full([BINS_TILE], pl.UINT16, 0)
    count = pl.cast(shards * COMPACT_TOPK, pl.INDEX)
    pivot_word = _select_candidates(values, ids, count, pl.cast(0, pl.INDEX), histogram, 4)
    _pivot = pl.tile.read(pivot_word, [0])
    winners = pl.reshape(pl.tile.slice(pl.reshape(values, [1, CAPACITY_TILE]), [1, COMPACT_TOPK], [0, 0]), [COMPACT_TOPK])
    tokens = pl.reshape(pl.tile.slice(pl.reshape(ids, [1, CAPACITY_TILE]), [1, COMPACT_TOPK], [0, 0]), [COMPACT_TOPK])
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
        values = pl.tile.store(pl.reshape(winners, [1, COMPACT_TOPK]), [row, 0], values)
        ids = pl.tile.store(pl.reshape(tokens, [1, COMPACT_TOPK]), [row, 0], ids)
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


@pl.jit.inline(auto_scope=False)
def prepare_read_rows(
    # decode_prepare produces [token, logical_slot, physical_pool_row, ...].
    proposals: pl.Tensor,
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    read_rows: pl.Out[pl.Tensor[[DECODE_BATCH * DECODE_SEQ], pl.INT32]],
    is_verify: pl.Out[pl.Tensor[[DECODE_BATCH * DECODE_SEQ], pl.INT8]],
    row_to_req: pl.Out[pl.Tensor[[DECODE_BATCH * DECODE_SEQ], pl.INT32]],
):
    """Map verify rows to physical compact pool rows and bonus rows to padding."""
    read_view = pl.reshape(read_rows, [1, DECODE_BATCH * DECODE_SEQ])
    verify_view = pl.reshape(is_verify, [1, DECODE_BATCH * DECODE_SEQ])
    request_view = pl.reshape(row_to_req, [1, DECODE_BATCH * DECODE_SEQ])
    tiles = (DECODE_BATCH + COMPACT_REQUEST_TILE - 1) // COMPACT_REQUEST_TILE
    with pl.spmd(pl.min(tiles, pl.system.available_aiv_count()), name_hint="compact_prepare_read_rows"):
        for tile in pl.range(pl.tile.get_block_idx(), tiles, pl.tile.get_block_num()):
            start_request = tile * COMPACT_REQUEST_TILE
            base = start_request * DECODE_SEQ
            reads = pl.tile.full([1, COMPACT_ROW_TILE], pl.INT32, 0)
            verify = pl.tile.full([1, COMPACT_ROW_TILE], pl.INT8, 0)
            requests = pl.tile.full([1, COMPACT_ROW_TILE], pl.INT32, -1)
            for i in pl.range(COMPACT_REQUEST_TILE):
                req = start_request + i
                if req < DECODE_BATCH:
                    width = pl.read(active_widths, [req])
                    for j in pl.unroll(DECODE_SEQ):
                        row = req * DECODE_SEQ + j
                        lane = i * DECODE_SEQ + j
                        if j < width:
                            pl.tile.write(requests, [0, lane], pl.cast(req, pl.INT32))
                            if j < width - 1:
                                slot = pl.read(proposals, [row, 1])
                                pool_row = pl.read(proposals, [row, 2])
                                step = pool_row - (slot + 1) * DSPARK_QUERY_WIDTH
                                if slot >= 0 and slot < DECODE_BATCH and step >= 0 and step < DSPARK_QUERY_WIDTH:
                                    pl.tile.write(reads, [0, lane], pl.cast((slot + 1) * DSPARK_QUERY_WIDTH + step, pl.INT32))
                                    pl.tile.write(verify, [0, lane], pl.cast(1, pl.INT8))
            count = pl.min(COMPACT_REQUEST_TILE, DECODE_BATCH - start_request)
            pl.store(pl.set_validshape(reads, 1, count * DECODE_SEQ), [0, base], read_view)
            pl.store(pl.set_validshape(verify, 1, count * DECODE_SEQ), [0, base], verify_view)
            pl.store(pl.set_validshape(requests, 1, count * DECODE_SEQ), [0, base], request_view)
    return read_rows, is_verify, row_to_req


@pl.jit.aiv
def sample_remap(
    draft_ids: pl.Tensor,
    draft_lp: pl.Tensor,
    draft_tokens: pl.Tensor,
    read_rows: pl.Tensor,
    target_ids: pl.Tensor,
    aligned: pl.Out[pl.Tensor],
    local_ids: pl.Out[pl.Tensor],
    identity: pl.Out[pl.Tensor],
    outside: pl.Out[pl.Tensor],
):
    block = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    rows = pl.tensor.dim(target_ids, 0)
    pool = pl.tile.create([VOCAB_TILE], pl.FP32, pl.Mem.Vec)
    local_ub = pl.tile.create([8], pl.INT32, pl.Mem.Vec)
    outside_ub = pl.tile.create([8], pl.UINT32, pl.Mem.Vec)

    # Stage both indirections once per worker. Pad the UB allocation to 32 bytes
    # but load only the valid entries, including for an odd batch or pool size.
    pool_rows = pl.tensor.dim(draft_tokens, 0)
    sources = pl.tile.load(
        read_rows, [0], [(rows + 7) // 8 * 8], valid_shape=[rows], target_memory=pl.Mem.Vec, cache=REMAP_LOAD_POLICY
    )
    tokens = pl.tile.load(
        draft_tokens, [0], [(pool_rows + 7) // 8 * 8], valid_shape=[pool_rows], target_memory=pl.Mem.Vec, cache=REMAP_LOAD_POLICY
    )
    for row in pl.range(block, rows, workers):
        target = pl.tile.load(target_ids, [row, 0], [1, COMPACT_TOPK], target_memory=pl.Mem.Vec, cache=REMAP_LOAD_POLICY)
        source_row = pl.tile.read(sources, [row])
        source = pl.cast(source_row, pl.INDEX)
        draft = pl.tile.load(draft_ids, [source, 0], [1, COMPACT_TOPK], target_memory=pl.Mem.Vec, cache=REMAP_LOAD_POLICY)
        logs = pl.tile.load(draft_lp, [source, 0], [1, COMPACT_TOPK], target_memory=pl.Mem.Vec, cache=REMAP_LOAD_POLICY)
        token = pl.tile.read(tokens, [source])
        target = pl.reshape(target, [COMPACT_TOPK])
        draft = pl.reshape(draft, [COMPACT_TOPK])
        logs = pl.reshape(logs, [COMPACT_TOPK])
        mapped = pl.tile.create([COMPACT_TOPK], pl.FP32, pl.Mem.Vec)

        # Reuse the same UB pool for three disjoint vocabulary ranges.
        with pl.reg_scope(auto_sync=False):
            mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
            blank = pl.reg.broadcast(COMPACT_NEG_INF, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            missing = pl.reg.broadcast(REMAP_MISSING, lanes=COMPACT_LANES_TILE, dtype=pl.UINT32)
            best = missing
            # Keep each final scatter outside the loop. Full 16-trip loops lose matches on A5.
            for band in pl.unroll(3):
                shift = pl.cast(-band * VOCAB_TILE, pl.INT32)
                for i in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE - 1):
                    offset = i * COMPACT_LANES_TILE
                    query = pl.reg.load(target, offset, lanes=COMPACT_LANES_TILE)
                    if band == 0:
                        pos = pl.reg.index_gen(pl.cast(offset, pl.UINT32), lanes=COMPACT_LANES_TILE, dtype=pl.UINT32)
                        match = pl.reg.compares(query, token, mask, predicate="eq")
                        candidate = pl.reg.select(match, pos, missing)
                        best = pl.reg.minimum(best, candidate, mask)
                    clear = query
                    if band > 0:
                        clear = pl.reg.adds(query, shift, mask)
                    clear_idx = pl.reg.interpret_cast(clear, dtype=pl.UINT32)
                    clear_mask = pl.reg.compares(clear_idx, VOCAB_TILE, mask, predicate="lt")
                    _cleared = pl.reg.scatter(pool, clear_idx, blank, clear_mask)
                offset = COMPACT_TOPK - COMPACT_LANES_TILE
                query = pl.reg.load(target, offset, lanes=COMPACT_LANES_TILE)
                if band == 0:
                    pos = pl.reg.index_gen(pl.cast(offset, pl.UINT32), lanes=COMPACT_LANES_TILE, dtype=pl.UINT32)
                    match = pl.reg.compares(query, token, mask, predicate="eq")
                    candidate = pl.reg.select(match, pos, missing)
                    best = pl.reg.minimum(best, candidate, mask)
                clear_last = query
                if band > 0:
                    clear_last = pl.reg.adds(query, shift, mask)
                clear_idx = pl.reg.interpret_cast(clear_last, dtype=pl.UINT32)
                clear_mask = pl.reg.compares(clear_idx, VOCAB_TILE, mask, predicate="lt")
                _cleared = pl.reg.scatter(pool, clear_idx, blank, clear_mask)
                pl.reg.mem_bar("VST_VST")

                for j in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE - 1):
                    draft_pos = j * COMPACT_LANES_TILE
                    key = pl.reg.load(draft, draft_pos, lanes=COMPACT_LANES_TILE)
                    value = pl.reg.load(logs, draft_pos, lanes=COMPACT_LANES_TILE)
                    update = key
                    if band > 0:
                        update = pl.reg.adds(key, shift, mask)
                    update_idx = pl.reg.interpret_cast(update, dtype=pl.UINT32)
                    update_mask = pl.reg.compares(update_idx, VOCAB_TILE, mask, predicate="lt")
                    _updated = pl.reg.scatter(pool, update_idx, value, update_mask)
                draft_pos = COMPACT_TOPK - COMPACT_LANES_TILE
                key = pl.reg.load(draft, draft_pos, lanes=COMPACT_LANES_TILE)
                value = pl.reg.load(logs, draft_pos, lanes=COMPACT_LANES_TILE)
                update_last = key
                if band > 0:
                    update_last = pl.reg.adds(key, shift, mask)
                update_idx = pl.reg.interpret_cast(update_last, dtype=pl.UINT32)
                update_mask = pl.reg.compares(update_idx, VOCAB_TILE, mask, predicate="lt")
                _updated = pl.reg.scatter(pool, update_idx, value, update_mask)
                pl.reg.mem_bar("VST_VLD")

                for k in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                    target_pos = k * COMPACT_LANES_TILE
                    target_id = pl.reg.load(target, target_pos, lanes=COMPACT_LANES_TILE)
                    lookup = target_id
                    if band > 0:
                        lookup = pl.reg.adds(target_id, shift, mask)
                    lookup_idx = pl.reg.interpret_cast(lookup, dtype=pl.UINT32)
                    lookup_mask = pl.reg.compares(lookup_idx, VOCAB_TILE, mask, predicate="lt")
                    result = pl.reg.gather(pool, lookup_idx, lookup_mask)
                    _written = pl.reg.store(mapped, target_pos, result, lookup_mask)
                if band < 2:
                    pl.reg.mem_bar("VLD_VST")

            # Locate the draft token in target order, or report -1 if absent.
            minimum = pl.reg.reduce_min(best, mask)
            local = pl.reg.interpret_cast(minimum, dtype=pl.INT32)
            _position = pl.reg.store(local_ub, 0, local)

        aligned_row = pl.reshape(mapped, [1, COMPACT_TOPK])
        aligned = pl.tile.store(aligned_row, [row, 0], aligned, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)

        pl.tensor.write(identity, [row], pl.cast(row, pl.INT32), cache=pl.CachePolicy.DCACHE_BYPASS)

        # Accumulate differences of quantized probabilities modulo 2**32.
        with pl.reg_scope():
            full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
            mass = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.UINT32)
            for v in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                mass_offset = v * COMPACT_LANES_TILE
                raw_lp = pl.reg.load(logs, mass_offset, lanes=COMPACT_LANES_TILE)
                kept_lp = pl.reg.load(mapped, mass_offset, lanes=COMPACT_LANES_TILE)
                raw_prob = pl.reg.exp(raw_lp, full)
                kept_prob = pl.reg.exp(kept_lp, full)
                raw_scaled = pl.reg.muls(raw_prob, COMPACT_SCALE, full)
                kept_scaled = pl.reg.muls(kept_prob, COMPACT_SCALE, full)
                raw_fixed = pl.reg.convert(raw_scaled, dtype=pl.INT32, rounding="Z", saturate=True)
                kept_fixed = pl.reg.convert(kept_scaled, dtype=pl.INT32, rounding="Z", saturate=True)
                raw_bits = pl.reg.interpret_cast(raw_fixed, dtype=pl.UINT32)
                kept_bits = pl.reg.interpret_cast(kept_fixed, dtype=pl.UINT32)
                diff = pl.reg.sub(raw_bits, kept_bits, full)
                mass = pl.reg.add(mass, diff, full)
            total = pl.reg.reduce_sum(mass, full)
            _mass = pl.reg.store(outside_ub, 0, total)

        local_id = pl.tile.read(local_ub, [0])
        pl.tensor.write(local_ids, [row], local_id, cache=pl.CachePolicy.DCACHE_BYPASS)
        outside_signed = pl.reinterpret_view(outside_ub, pl.INT32)
        excluded = pl.tile.read(outside_signed, [0])
        pl.tensor.write(outside, [row], excluded, cache=pl.CachePolicy.DCACHE_BYPASS)
    return aligned, local_ids, identity, outside


@pl.jit.aiv
def fused_sampling_aiv(
    logits: pl.Tensor,
    temperatures: pl.Tensor,
    top_ps: pl.Tensor,
    top_ks: pl.Tensor,
    aligned: pl.Tensor,
    identity: pl.Tensor,
    local_ids: pl.Tensor,
    outside: pl.Tensor,
    seeds: pl.Tensor,
    positions: pl.Tensor,
    is_verify: pl.Tensor,
    p_out: pl.InOut[pl.Tensor],
    q_out: pl.InOut[pl.Tensor],
    logprobs: pl.InOut[pl.Tensor],
    selected: pl.InOut[pl.Tensor],
    accepted: pl.InOut[pl.Tensor],
    selected_draft_lp: pl.InOut[pl.Tensor],
    verify_enabled: pl.constexpr,
    control_stride: pl.constexpr,
):
    block = pl.tile.get_block_idx()
    rows = pl.tensor.dim(logits, 0)
    workers = pl.tile.get_block_num()
    slots = (rows + workers - 1 - block) // workers
    lse_state = pl.tile.create([3 * COMPACT_LANES_TILE], pl.FP32, pl.Mem.Vec)
    search_state = pl.tile.create([3 * COMPACT_LANES_TILE], pl.FP32, pl.Mem.Vec)
    if not verify_enabled:
        count_state = pl.tile.create([COMPACT_LANES_TILE], pl.INT32, pl.Mem.Vec)
    quota_state: pl.Tile[[COMPACT_LANES_TILE], pl.INT32, pl.Mem.Vec] = pl.tile.full([COMPACT_LANES_TILE], pl.INT32, 0)
    mask_tile = pl.tile.create([COMPACT_TOPK], pl.INT32, pl.Mem.Vec)
    p_cdf: pl.Tile[[COMPACT_TOPK], pl.UINT32, pl.Mem.Vec] = pl.tile.full([COMPACT_TOPK], pl.UINT32, 0)
    q_cdf: pl.Tile[[COMPACT_TOPK], pl.UINT32, pl.Mem.Vec] = pl.tile.full([COMPACT_TOPK], pl.UINT32, 0)
    for wave in pl.range(slots):
        row = block + wave * workers
        request = row // control_stride
        temperature = pl.tensor.read(temperatures, [request])
        top_p = pl.tensor.read(top_ps, [request])
        row_k = pl.cast(COMPACT_TOPK, pl.INT32)
        if not verify_enabled:
            requested_k = pl.tensor.read(top_ks, [request])
            if requested_k > 0 and requested_k < COMPACT_TOPK:
                row_k = requested_k
        inv_temp = pl.cast(1.0, pl.FP32) / temperature
        raw = pl.tile.load(logits, [row, 0], [1, COMPACT_TOPK], target_memory=pl.Mem.Vec)
        raw = pl.reshape(raw, [COMPACT_TOPK])

        with pl.reg_scope():
            lse_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
            lse_one = pl.reg.active_mask(1, lanes=COMPACT_LANES_TILE)
            lse_max = pl.reg.broadcast(COMPACT_NEG_INF, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            for a in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                lse_values = pl.reg.load(raw, a * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
                lse_max = pl.reg.maximum(lse_max, lse_values, lse_mask)
            lse_peak = pl.reg.reduce_max(lse_max, lse_mask)
            lse_peak_vec = pl.reg.group_broadcast(lse_peak, lanes=COMPACT_LANES_TILE)
            lse_sum = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            for b in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                lse_input = pl.reg.load(raw, b * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
                lse_shift = pl.reg.sub(lse_input, lse_peak_vec, lse_mask)
                lse_scaled = pl.reg.muls(lse_shift, inv_temp, lse_mask)
                lse_weight = pl.reg.exp(lse_scaled, lse_mask)
                lse_sum = pl.reg.add(lse_sum, lse_weight, lse_mask)
            lse_total = pl.reg.reduce_sum(lse_sum, lse_mask, reassoc=True)
            lse_total_vec = pl.reg.group_broadcast(lse_total, lanes=COMPACT_LANES_TILE)
            lse_log = pl.reg.log(lse_total_vec, lse_one)
            lse_l0 = pl.reg.neg(lse_log, lse_one)
            lse_l1 = pl.reg.neg(lse_peak_vec, lse_one)
            lse_state = pl.reg.store(lse_state, 0, lse_l0, lse_one)
            lse_state = pl.reg.store(lse_state, COMPACT_LANES_TILE, lse_l1, lse_one)
        lse0 = pl.tile.read(lse_state, [0])
        lse1 = pl.tile.read(lse_state, [COMPACT_LANES_TILE])

        filter_active = True
        if not verify_enabled:
            filter_active = top_p < 1.0 or row_k < COMPACT_TOPK
        if filter_active:
            probs = pl.tile.create([COMPACT_TOPK], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                prob_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                prob_inv = pl.reg.broadcast(inv_temp, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                prob_lse0 = pl.reg.broadcast(lse0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                prob_zero = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                prob_sum = prob_zero
                for c in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                    prob_off = c * COMPACT_LANES_TILE
                    prob_input = pl.reg.load(raw, prob_off, lanes=COMPACT_LANES_TILE)
                    prob_shift = pl.reg.adds(prob_input, lse1, prob_mask)
                    prob_norm = pl.reg.mula(prob_lse0, prob_shift, prob_inv, prob_mask)
                    prob_exp = pl.reg.exp(prob_norm, prob_mask)
                    prob_keep = pl.reg.compares(prob_exp, COMPACT_MIN_PROB, prob_mask, predicate='ge')
                    prob_weight = pl.reg.select(prob_keep, prob_exp, prob_zero)
                    probs_write = pl.reg.store(probs, prob_off, prob_weight)
                    prob_sum = pl.reg.add(prob_sum, prob_weight, prob_mask)
                prob_mass = pl.reg.reduce_sum(prob_sum, prob_mask, reassoc=True)
                lse_state = pl.reg.store(lse_state, 2 * COMPACT_LANES_TILE, prob_mass)
            lo = pl.cast(COMPACT_MIN_PROB, pl.FP32)
            hi = pl.cast(1.001, pl.FP32)
            hi_mass = pl.cast(0.0, pl.FP32)
            hi_count = pl.cast(0, pl.INT32)
            target_mass = top_p
            if top_p < COMPACT_MIN_PROB:
                target_mass = pl.cast(COMPACT_MIN_PROB, pl.FP32)
            for step in pl.range(COMPACT_SEARCH_ROUNDS):
                with pl.reg_scope():
                    search_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                    search_one = pl.reg.active_mask(1, lanes=COMPACT_LANES_TILE)
                    search_lo = pl.reg.broadcast(lo, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                    search_hi = pl.reg.broadcast(hi, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                    search_left = pl.reg.interpret_cast(search_lo, dtype=pl.INT32)
                    search_right = pl.reg.interpret_cast(search_hi, dtype=pl.INT32)
                    search_width = pl.reg.sub(search_right, search_left, search_mask)
                    search_q0_delta = pl.reg.shift_rights(search_width, 2, search_mask)
                    search_q1_delta = pl.reg.shift_rights(search_width, 1, search_mask)
                    search_width3 = pl.reg.adds(search_width, 3, search_mask)
                    search_q2_delta = pl.reg.shift_rights(search_width3, 2, search_mask)
                    search_q0_i = pl.reg.add(search_left, search_q0_delta, search_mask)
                    search_q1_i = pl.reg.add(search_left, search_q1_delta, search_mask)
                    search_q2_i = pl.reg.sub(search_right, search_q2_delta, search_mask)
                    search_q0 = pl.reg.interpret_cast(search_q0_i, dtype=pl.FP32)
                    search_q1 = pl.reg.interpret_cast(search_q1_i, dtype=pl.FP32)
                    search_q2 = pl.reg.interpret_cast(search_q2_i, dtype=pl.FP32)
                    search_zero = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                    search_sum0 = search_zero
                    search_sum1 = search_zero
                    search_sum2 = search_zero
                    if not verify_enabled:
                        count_zero = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        count_one = pl.reg.broadcast(1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        search_count0 = count_zero
                        search_count1 = count_zero
                        search_count2 = count_zero
                    for d in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                        search_p = pl.reg.load(probs, d * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
                        search_keep0 = pl.reg.compare(search_p, search_q0, search_mask, predicate='ge')
                        search_keep1 = pl.reg.compare(search_p, search_q1, search_mask, predicate='ge')
                        search_keep2 = pl.reg.compare(search_p, search_q2, search_mask, predicate='ge')
                        search_next0 = pl.reg.add(search_sum0, search_p, search_mask)
                        search_next1 = pl.reg.add(search_sum1, search_p, search_mask)
                        search_next2 = pl.reg.add(search_sum2, search_p, search_mask)
                        search_sum0 = pl.reg.select(search_keep0, search_next0, search_sum0)
                        search_sum1 = pl.reg.select(search_keep1, search_next1, search_sum1)
                        search_sum2 = pl.reg.select(search_keep2, search_next2, search_sum2)
                        if not verify_enabled:
                            search_count0 = pl.reg.add(search_count0, pl.reg.select(search_keep0, count_one, count_zero), search_mask)
                            search_count1 = pl.reg.add(search_count1, pl.reg.select(search_keep1, count_one, count_zero), search_mask)
                            search_count2 = pl.reg.add(search_count2, pl.reg.select(search_keep2, count_one, count_zero), search_mask)
                    search_m0 = pl.reg.reduce_sum(search_sum0, search_mask, reassoc=True)
                    search_m1 = pl.reg.reduce_sum(search_sum1, search_mask, reassoc=True)
                    search_m2 = pl.reg.reduce_sum(search_sum2, search_mask, reassoc=True)
                    search_m0 = pl.reg.group_broadcast(search_m0, lanes=COMPACT_LANES_TILE)
                    search_m1 = pl.reg.group_broadcast(search_m1, lanes=COMPACT_LANES_TILE)
                    search_m2 = pl.reg.group_broadcast(search_m2, lanes=COMPACT_LANES_TILE)
                    search_hit0 = pl.reg.compares(search_m0, target_mass, search_mask, predicate='ge')
                    search_hit1 = pl.reg.compares(search_m1, target_mass, search_mask, predicate='ge')
                    search_hit2 = pl.reg.compares(search_m2, target_mass, search_mask, predicate='ge')
                    if not verify_enabled:
                        search_c0 = pl.reg.group_broadcast(pl.reg.reduce_sum(search_count0, search_mask, reassoc=True), lanes=COMPACT_LANES_TILE)
                        search_c1 = pl.reg.group_broadcast(pl.reg.reduce_sum(search_count1, search_mask, reassoc=True), lanes=COMPACT_LANES_TILE)
                        search_c2 = pl.reg.group_broadcast(pl.reg.reduce_sum(search_count2, search_mask, reassoc=True), lanes=COMPACT_LANES_TILE)
                        search_top_p = pl.reg.broadcast(top_p, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                        search_p_active = pl.reg.compares(search_top_p, 1.0, search_mask, predicate='lt')
                        search_k = pl.reg.broadcast(row_k, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        search_k_active = pl.reg.compares(search_k, COMPACT_TOPK, search_mask, predicate='lt')
                        search_hit0 = pl.reg.mask_and(search_hit0, search_p_active)
                        search_hit1 = pl.reg.mask_and(search_hit1, search_p_active)
                        search_hit2 = pl.reg.mask_and(search_hit2, search_p_active)
                        search_hit0 = pl.reg.mask_or(search_hit0, pl.reg.mask_and(search_k_active, pl.reg.compare(search_c0, search_k, search_mask, predicate='ge')))
                        search_hit1 = pl.reg.mask_or(search_hit1, pl.reg.mask_and(search_k_active, pl.reg.compare(search_c1, search_k, search_mask, predicate='ge')))
                        search_hit2 = pl.reg.mask_or(search_hit2, pl.reg.mask_and(search_k_active, pl.reg.compare(search_c2, search_k, search_mask, predicate='ge')))
                    search_new_lo = pl.reg.select(search_hit0, search_q0, search_lo)
                    search_new_lo = pl.reg.select(search_hit1, search_q1, search_new_lo)
                    search_new_lo = pl.reg.select(search_hit2, search_q2, search_new_lo)
                    search_new_hi = pl.reg.select(search_hit0, search_q1, search_q0)
                    search_new_hi = pl.reg.select(search_hit1, search_q2, search_new_hi)
                    search_new_hi = pl.reg.select(search_hit2, search_hi, search_new_hi)
                    search_prev_hi_mass = pl.reg.broadcast(hi_mass, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                    search_hi_mass = pl.reg.select(search_hit0, search_m1, search_m0)
                    search_hi_mass = pl.reg.select(search_hit1, search_m2, search_hi_mass)
                    search_hi_mass = pl.reg.select(search_hit2, search_prev_hi_mass, search_hi_mass)
                    search_state = pl.reg.store(search_state, 0, search_new_lo, search_one)
                    search_state = pl.reg.store(search_state, COMPACT_LANES_TILE, search_new_hi, search_one)
                    search_state = pl.reg.store(search_state, 2 * COMPACT_LANES_TILE, search_hi_mass, search_one)
                    if not verify_enabled:
                        prev_count = pl.reg.broadcast(hi_count, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        next_count = pl.reg.select(search_hit0, search_c1, search_c0)
                        next_count = pl.reg.select(search_hit1, search_c2, next_count)
                        next_count = pl.reg.select(search_hit2, prev_count, next_count)
                        count_state = pl.reg.store(count_state, 0, next_count, search_one)
                lo = pl.tile.read(search_state, [0])
                hi = pl.tile.read(search_state, [COMPACT_LANES_TILE])
                hi_mass = pl.tile.read(search_state, [2 * COMPACT_LANES_TILE])
                if not verify_enabled:
                    hi_count = pl.tile.read(count_state, [0])

            with pl.reg_scope():
                tie_div_one = pl.reg.active_mask(1, lanes=COMPACT_LANES_TILE)
                tie_div_target = pl.reg.broadcast(target_mass, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                tie_div_mass = pl.reg.broadcast(hi_mass, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                tie_div_divisor = pl.reg.broadcast(lo, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                tie_div_need = pl.reg.sub(tie_div_target, tie_div_mass, tie_div_one)
                tie_div_amount = pl.reg.div(tie_div_need, tie_div_divisor, tie_div_one)
                tie_div_bits = pl.reg.interpret_cast(tie_div_amount, dtype=pl.INT32)
                tie_div_prev_bits = pl.reg.adds(tie_div_bits, -1, tie_div_one)
                tie_div_next_bits = pl.reg.adds(tie_div_bits, 1, tie_div_one)
                tie_div_prev = pl.reg.interpret_cast(tie_div_prev_bits, dtype=pl.FP32)
                tie_div_next_amount = pl.reg.interpret_cast(tie_div_next_bits, dtype=pl.FP32)
                tie_div_negative_divisor = pl.reg.neg(tie_div_divisor, tie_div_one)
                tie_div_error = pl.reg.mula(tie_div_need, tie_div_amount, tie_div_negative_divisor, tie_div_one)
                tie_div_prev_error = pl.reg.mula(tie_div_need, tie_div_prev, tie_div_negative_divisor, tie_div_one)
                tie_div_next_error = pl.reg.mula(tie_div_need, tie_div_next_amount, tie_div_negative_divisor, tie_div_one)
                tie_div_error = pl.reg.abs(tie_div_error, tie_div_one)
                tie_div_prev_error = pl.reg.abs(tie_div_prev_error, tie_div_one)
                tie_div_next_error = pl.reg.abs(tie_div_next_error, tie_div_one)
                tie_div_keep = pl.reg.compare(tie_div_error, tie_div_prev_error, tie_div_one, predicate='lt')
                tie_div_nearest = pl.reg.select(tie_div_keep, tie_div_amount, tie_div_prev)
                tie_div_min_error = pl.reg.select(tie_div_keep, tie_div_error, tie_div_prev_error)
                tie_div_choose_next = pl.reg.compare(tie_div_next_error, tie_div_min_error, tie_div_one, predicate='lt')
                tie_div_nearest = pl.reg.select(tie_div_choose_next, tie_div_next_amount, tie_div_nearest)
                tie_div_magnitude = pl.reg.abs(tie_div_amount, tie_div_one)
                tie_div_zero = pl.reg.compares(tie_div_amount, 0.0, tie_div_one, predicate='eq')
                tie_div_nonfinite = pl.reg.compares(tie_div_magnitude, 3.4028234663852886e38, tie_div_one, predicate='gt')
                tie_div_nan = pl.reg.compare(tie_div_amount, tie_div_amount, tie_div_one, predicate='ne')
                tie_div_special = pl.reg.mask_or(tie_div_zero, tie_div_nonfinite)
                tie_div_special = pl.reg.mask_or(tie_div_special, tie_div_nan)
                tie_div_nearest = pl.reg.select(tie_div_special, tie_div_amount, tie_div_nearest)
                tie_div_quota = pl.reg.minimums(tie_div_nearest, 1024.0, tie_div_one)
                tie_div_quota = pl.reg.maximums(tie_div_quota, 0.0, tie_div_one)
                tie_div_quota = pl.reg.convert(tie_div_quota, dtype=pl.INT32, rounding='C', saturate=False)
                quota_state = pl.reg.store(quota_state, 0, tie_div_quota, tie_div_one)
            quota_count = pl.tile.read(quota_state, [0])
            if not verify_enabled:
                if top_p >= 1.0:
                    quota_count = pl.cast(COMPACT_TOPK, pl.INT32)
                if row_k < COMPACT_TOPK:
                    quota_count = pl.cast(pl.min(quota_count, pl.max(row_k - hi_count, 0)), pl.INT32)
            with pl.reg_scope():
                filter_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                filter_ones = pl.reg.broadcast(1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                filter_zeros = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                filter_lane = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                filter_last = pl.reg.broadcast(COMPACT_LANES_TILE - 1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                # Ties in lane i contribute to bin 2*i. Non-ties fall outside the 128 cumulative bins.
                filter_bins = pl.reg.add(filter_lane, filter_lane, filter_mask)
                filter_skip = pl.reg.broadcast(255, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                filter_carry = filter_zeros
                filter_sum = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                for e in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                    filter_off = e * COMPACT_LANES_TILE
                    filter_prob = pl.reg.load(probs, filter_off, lanes=COMPACT_LANES_TILE)
                    filter_equal = pl.reg.compares(filter_prob, lo, filter_mask, predicate='eq')
                    filter_ids = pl.reg.select(filter_equal, filter_bins, filter_skip)
                    filter_bytes = pl.reg.convert(filter_ids, dtype=pl.UINT8, saturate=False)
                    filter_prior = pl.reg.interpret_cast(filter_carry, dtype=pl.UINT16)
                    filter_counts = pl.reg.chist(filter_prior, filter_bytes, filter_mask)
                    # Both halves of each pair hold the inclusive tie count. Carry the last pair to all lanes.
                    filter_pairs = pl.reg.interpret_cast(filter_counts, dtype=pl.INT32)
                    filter_prefix = pl.reg.shift_rights(filter_pairs, 16, filter_mask)
                    filter_carry = pl.reg.gather_lanes(filter_pairs, filter_last)
                    filter_high = pl.reg.compares(filter_prob, lo, filter_mask, predicate='gt')
                    filter_quota = pl.reg.compares(filter_prefix, quota_count, filter_mask, predicate='le')
                    filter_tie = pl.reg.mask_and(filter_equal, filter_quota)
                    filter_keep = pl.reg.mask_or(filter_tie, filter_high)
                    filter_bits = pl.reg.select(filter_keep, filter_ones, filter_zeros)
                    filter_mask_write = pl.reg.store(mask_tile, filter_off, filter_bits)
                    filter_next = pl.reg.add(filter_sum, filter_prob, filter_mask)
                    filter_sum = pl.reg.select(filter_keep, filter_next, filter_sum)
                filter_total = pl.reg.reduce_sum(filter_sum, filter_mask, reassoc=True)
                filter_total_vec = pl.reg.group_broadcast(filter_total, lanes=COMPACT_LANES_TILE)
                filter_log = pl.reg.log(filter_total_vec, filter_mask)
                filter_one = pl.reg.active_mask(1, lanes=COMPACT_LANES_TILE)
                lse_state = pl.reg.store(lse_state, 2 * COMPACT_LANES_TILE, filter_log, filter_one)
            log_mass = pl.tile.read(lse_state, [2 * COMPACT_LANES_TILE])
        else:
            mask_tile = pl.tile.full([COMPACT_TOPK], pl.INT32, 1)
            log_mass = pl.cast(0.0, pl.FP32)
        final = raw
        with pl.reg_scope():
            final_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
            final_inv = pl.reg.broadcast(inv_temp, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            final_lse0 = pl.reg.broadcast(lse0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            final_mass = pl.reg.broadcast(log_mass, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            final_inf = pl.reg.broadcast(COMPACT_NEG_INF, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            for g in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                final_off = g * COMPACT_LANES_TILE
                final_input = pl.reg.load(final, final_off, lanes=COMPACT_LANES_TILE)
                final_shift = pl.reg.adds(final_input, lse1, final_mask)
                final_norm = pl.reg.mula(final_lse0, final_shift, final_inv, final_mask)
                final_lp = pl.reg.sub(final_norm, final_mass, final_mask)
                final_saved = pl.reg.load(mask_tile, final_off, lanes=COMPACT_LANES_TILE)
                final_keep = pl.reg.compares(final_saved, 0, final_mask, predicate='gt')
                final_lp = pl.reg.select(final_keep, final_lp, final_inf)
                final_write = pl.reg.store(final, final_off, final_lp)
        final = pl.reshape(final, [1, COMPACT_TOPK])
        logprobs = pl.tile.store(final, [row, 0], logprobs, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        verify = False
        draft_row = pl.cast(0, pl.INDEX)
        if verify_enabled:
            verify = pl.tensor.read(is_verify, [row]) != 0
            draft_row = pl.cast(pl.tensor.read(identity, [row]), pl.INDEX)
        target = pl.reshape(final, [COMPACT_TOPK])
        with pl.reg_scope():
            p_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
            p_lane = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            p_last = pl.reg.broadcast(COMPACT_LANES_TILE - 1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            p_zero = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.UINT32)
            p_carry = p_zero
            for p_i in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                p_offset = p_i * COMPACT_LANES_TILE
                p_value = pl.reg.load(target, p_offset, lanes=COMPACT_LANES_TILE)
                p_prob = pl.reg.exp(p_value, p_mask)
                p_scaled = pl.reg.muls(p_prob, COMPACT_SCALE, p_mask)
                p_fixed = pl.reg.convert(p_scaled, dtype=pl.INT32, rounding='Z', saturate=True)
                p_prefix = pl.reg.interpret_cast(p_fixed, dtype=pl.UINT32)
                for p_s in pl.unroll(6):
                    p_distance = pl.cast(1 << p_s, pl.INT32)
                    p_idx = pl.reg.adds(p_lane, -p_distance, p_mask)
                    p_idx = pl.reg.bitwise_and(p_idx, p_last, p_mask)
                    p_shifted = pl.reg.gather_lanes(p_prefix, p_idx)
                    p_valid = pl.reg.compares(p_lane, p_distance, p_mask, predicate='ge')
                    p_delta = pl.reg.select(p_valid, p_shifted, p_zero)
                    p_prefix = pl.reg.add(p_prefix, p_delta, p_mask)
                p_prefix = pl.reg.add(p_prefix, p_carry, p_mask)
                p_carry = pl.reg.gather_lanes(p_prefix, p_last)
                p_write = pl.reg.store(p_cdf, p_offset, p_prefix)
        if verify:
            draft = pl.tile.load(aligned, [draft_row, 0], [1, COMPACT_TOPK], target_memory=pl.Mem.Vec)
            draft = pl.reshape(draft, [COMPACT_TOPK])
            with pl.reg_scope():
                q_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                q_lane = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                q_last = pl.reg.broadcast(COMPACT_LANES_TILE - 1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                q_zero = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.UINT32)
                q_carry = q_zero
                for q_i in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                    q_offset = q_i * COMPACT_LANES_TILE
                    q_value = pl.reg.load(draft, q_offset, lanes=COMPACT_LANES_TILE)
                    q_prob = pl.reg.exp(q_value, q_mask)
                    q_scaled = pl.reg.muls(q_prob, COMPACT_SCALE, q_mask)
                    q_fixed = pl.reg.convert(q_scaled, dtype=pl.INT32, rounding='Z', saturate=True)
                    q_prefix = pl.reg.interpret_cast(q_fixed, dtype=pl.UINT32)
                    for q_s in pl.unroll(6):
                        q_distance = pl.cast(1 << q_s, pl.INT32)
                        q_idx = pl.reg.adds(q_lane, -q_distance, q_mask)
                        q_idx = pl.reg.bitwise_and(q_idx, q_last, q_mask)
                        q_shifted = pl.reg.gather_lanes(q_prefix, q_idx)
                        q_valid = pl.reg.compares(q_lane, q_distance, q_mask, predicate='ge')
                        q_delta = pl.reg.select(q_valid, q_shifted, q_zero)
                        q_prefix = pl.reg.add(q_prefix, q_delta, q_mask)
                    q_prefix = pl.reg.add(q_prefix, q_carry, q_mask)
                    q_carry = pl.reg.gather_lanes(q_prefix, q_last)
                    q_write = pl.reg.store(q_cdf, q_offset, q_prefix)
        p_bits = pl.reshape(pl.reinterpret_view(p_cdf, pl.INT32), [1, COMPACT_TOPK])
        p_out = pl.tile.store(p_bits, [row, 0], p_out)
        if verify:
            q_bits = pl.reshape(pl.reinterpret_view(q_cdf, pl.INT32), [1, COMPACT_TOPK])
            q_out = pl.tile.store(q_bits, [row, 0], q_out)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    with pl.simt_scope(dims=(1, 1, 1)):
        for slot in pl.range(slots):
            row = block + slot * workers
            row_verify = False
            sample_draft_row = pl.cast(0, pl.INT32)
            if verify_enabled:
                row_verify = pl.simt.load(is_verify, (row,), l1cache="uncache") != 0
                sample_draft_row = pl.simt.load(identity, (row,), l1cache="uncache")
            seed_bits = pl.simt.load(seeds, (row // control_stride,), l1cache="uncache")
            seed = pl.simt.bitcast(seed_bits, pl.UINT64)
            position = pl.simt.load(positions, (row,), l1cache="uncache")
            sequence = pl.cast(position, pl.UINT64) * 3
            resid = pl.cast(-1, pl.INT32)
            if verify_enabled:
                resid = pl.simt.load(local_ids, (sample_draft_row,), l1cache="uncache")
                draft_lp = pl.const(COMPACT_NEG_INF, pl.FP32)
                if resid >= 0:
                    draft_lp = pl.simt.load(aligned, (sample_draft_row, resid), l1cache="uncache")
                pl.simt.store(selected_draft_lp, (row,), draft_lp, l1cache="uncache")
            accept = True
            sample_id = pl.cast(-1, pl.INT32)
            total = pl.simt.bitcast(pl.simt.load(p_out, (row, COMPACT_TOPK - 1), l1cache="uncache"), pl.UINT32)
            if row_verify:
                zp = pl.cast(total, pl.INT64)
                outside_bits = pl.simt.load(outside, (row,), l1cache="uncache")
                outside_mass = pl.cast(pl.simt.bitcast(outside_bits, pl.UINT32), pl.INT64)
                q_total = pl.simt.bitcast(pl.simt.load(q_out, (row, COMPACT_TOPK - 1), l1cache="uncache"), pl.UINT32)
                zq = pl.cast(q_total, pl.INT64) + outside_mass
                if SYNTHETIC_K5:
                    # Benchmark only. Two guaranteed drafts plus a 51% third draft.
                    draft_offset = row % control_stride
                    accept = draft_offset < 2
                    if draft_offset == 2:
                        gate_counter = pl.const(0, pl.UINT64)
                        gate_sequence = sequence + pl.const(1, pl.UINT64)
                        gate_key0 = pl.cast(seed, pl.UINT32)
                        gate_key1 = pl.cast(seed >> 32, pl.UINT32)
                        gate_c0 = pl.cast(gate_counter, pl.UINT32)
                        gate_c1 = pl.cast(gate_counter >> 32, pl.UINT32)
                        gate_c2 = pl.cast(gate_sequence, pl.UINT32)
                        gate_c3 = pl.cast(gate_sequence >> 32, pl.UINT32)
                        for gate_round in pl.unroll(10):
                            gate_m0 = pl.cast(gate_c0, pl.UINT64) * pl.const(0xD2511F53, pl.UINT64)
                            gate_m1 = pl.cast(gate_c2, pl.UINT64) * pl.const(0xCD9E8D57, pl.UINT64)
                            gate_c0 = pl.cast(gate_m1 >> 32, pl.UINT32) ^ gate_c1 ^ gate_key0
                            gate_c1 = pl.cast(gate_m1, pl.UINT32)
                            gate_c2 = pl.cast(gate_m0 >> 32, pl.UINT32) ^ gate_c3 ^ gate_key1
                            gate_c3 = pl.cast(gate_m0, pl.UINT32)
                            if gate_round < 9:
                                gate_key0 = gate_key0 + pl.const(0x9E3779B9, pl.UINT32)
                                gate_key1 = gate_key1 + pl.const(0xBB67AE85, pl.UINT32)
                        accept = gate_c0 < pl.const(2190433321, pl.UINT32)
                    sample_id = pl.const(0, pl.INT32)
                    if accept:
                        if resid >= 0:
                            sample_id = resid
                    else:
                        # Recover from normalized positive P-Q. Keep all probability mass in int64.
                        mass_total = pl.const(0, pl.INT64)
                        prev_p_tot = pl.const(0, pl.INT64)
                        prev_q_tot = pl.const(0, pl.INT64)
                        for idx_tot in pl.range(COMPACT_TOPK):
                            cdf_p_tot = pl.cast(pl.simt.bitcast(pl.simt.load(p_out, (row, idx_tot), l1cache="uncache"), pl.UINT32), pl.INT64)
                            cdf_q_tot = pl.cast(pl.simt.bitcast(pl.simt.load(q_out, (row, idx_tot), l1cache="uncache"), pl.UINT32), pl.INT64)
                            mass_tot = zq * (cdf_p_tot - prev_p_tot) - zp * (cdf_q_tot - prev_q_tot)
                            prev_p_tot = cdf_p_tot
                            prev_q_tot = cdf_q_tot
                            if mass_tot > 0:
                                mass_total = mass_total + mass_tot
                        if mass_total > 0:
                            r64_sequence = sequence + pl.const(2, pl.UINT64)
                            r64_limit = pl.cast(mass_total, pl.UINT64)
                            r64_cutoff = (~pl.const(0, pl.UINT64)) // r64_limit * r64_limit
                            r64_sample = r64_cutoff
                            r64_counter = pl.const(0, pl.UINT64)
                            while r64_sample >= r64_cutoff:
                                r64_key0 = pl.cast(seed, pl.UINT32)
                                r64_key1 = pl.cast(seed >> 32, pl.UINT32)
                                r64_c0 = pl.cast(r64_counter, pl.UINT32)
                                r64_c1 = pl.cast(r64_counter >> 32, pl.UINT32)
                                r64_c2 = pl.cast(r64_sequence, pl.UINT32)
                                r64_c3 = pl.cast(r64_sequence >> 32, pl.UINT32)
                                for r64_round in pl.unroll(10):
                                    r64_m0 = pl.cast(r64_c0, pl.UINT64) * pl.const(0xD2511F53, pl.UINT64)
                                    r64_m1 = pl.cast(r64_c2, pl.UINT64) * pl.const(0xCD9E8D57, pl.UINT64)
                                    r64_c0 = pl.cast(r64_m1 >> 32, pl.UINT32) ^ r64_c1 ^ r64_key0
                                    r64_c1 = pl.cast(r64_m1, pl.UINT32)
                                    r64_c2 = pl.cast(r64_m0 >> 32, pl.UINT32) ^ r64_c3 ^ r64_key1
                                    r64_c3 = pl.cast(r64_m0, pl.UINT32)
                                    if r64_round < 9:
                                        r64_key0 = r64_key0 + pl.const(0x9E3779B9, pl.UINT32)
                                        r64_key1 = r64_key1 + pl.const(0xBB67AE85, pl.UINT32)
                                r64_sample = (pl.cast(r64_c0, pl.UINT64) << 32) | pl.cast(r64_c1, pl.UINT64)
                                if r64_sample >= r64_cutoff:
                                    r64_sample = (pl.cast(r64_c2, pl.UINT64) << 32) | pl.cast(r64_c3, pl.UINT64)
                                r64_counter = r64_counter + pl.const(1, pl.UINT64)
                            random_u64 = r64_sample % r64_limit
                            random_value = pl.cast(random_u64, pl.INT64)
                            prev_p_pick = pl.const(0, pl.INT64)
                            prev_q_pick = pl.const(0, pl.INT64)
                            for idx_pick in pl.range(COMPACT_TOPK):
                                cdf_p_pick = pl.cast(pl.simt.bitcast(pl.simt.load(p_out, (row, idx_pick), l1cache="uncache"), pl.UINT32), pl.INT64)
                                cdf_q_pick = pl.cast(pl.simt.bitcast(pl.simt.load(q_out, (row, idx_pick), l1cache="uncache"), pl.UINT32), pl.INT64)
                                mass_pick = zq * (cdf_p_pick - prev_p_pick) - zp * (cdf_q_pick - prev_q_pick)
                                prev_p_pick = cdf_p_pick
                                prev_q_pick = cdf_q_pick
                                if mass_pick > 0 and random_value >= 0:
                                    if random_value < mass_pick:
                                        sample_id = pl.cast(idx_pick, pl.INT32)
                                    random_value = random_value - mass_pick
                else:
                    px = pl.const(0, pl.INT64)
                    qx = zp * outside_mass
                    pp = pl.const(0, pl.INT64)
                    qp = pl.const(0, pl.INT64)
                    qx_end = pl.const(0, pl.INT64)
                    if resid >= 0:
                        if resid > 0:
                            pp = pl.cast(pl.simt.bitcast(pl.simt.load(p_out, (row, resid - 1), l1cache="uncache"), pl.UINT32), pl.INT64)
                            qp = pl.cast(pl.simt.bitcast(pl.simt.load(q_out, (row, resid - 1), l1cache="uncache"), pl.UINT32), pl.INT64)
                        px_end = pl.cast(pl.simt.bitcast(pl.simt.load(p_out, (row, resid), l1cache="uncache"), pl.UINT32), pl.INT64)
                        qx_end = pl.cast(pl.simt.bitcast(pl.simt.load(q_out, (row, resid), l1cache="uncache"), pl.UINT32), pl.INT64)
                        px = zq * (px_end - pp)
                        qx = zp * (qx_end - qp)
                    random_value = pl.const(0, pl.INT64)
                    if px < qx:
                        r64_sequence = sequence + pl.const(2, pl.UINT64)
                        r64_limit = pl.cast(qx, pl.UINT64)
                        r64_cutoff = (~pl.const(0, pl.UINT64)) // r64_limit * r64_limit
                        r64_sample = r64_cutoff
                        r64_counter = pl.const(0, pl.UINT64)
                        while r64_sample >= r64_cutoff:
                            r64_key0 = pl.cast(seed, pl.UINT32)
                            r64_key1 = pl.cast(seed >> 32, pl.UINT32)
                            r64_c0 = pl.cast(r64_counter, pl.UINT32)
                            r64_c1 = pl.cast(r64_counter >> 32, pl.UINT32)
                            r64_c2 = pl.cast(r64_sequence, pl.UINT32)
                            r64_c3 = pl.cast(r64_sequence >> 32, pl.UINT32)
                            for r64_round in pl.unroll(10):
                                r64_m0 = pl.cast(r64_c0, pl.UINT64) * pl.const(0xD2511F53, pl.UINT64)
                                r64_m1 = pl.cast(r64_c2, pl.UINT64) * pl.const(0xCD9E8D57, pl.UINT64)
                                r64_c0 = pl.cast(r64_m1 >> 32, pl.UINT32) ^ r64_c1 ^ r64_key0
                                r64_c1 = pl.cast(r64_m1, pl.UINT32)
                                r64_c2 = pl.cast(r64_m0 >> 32, pl.UINT32) ^ r64_c3 ^ r64_key1
                                r64_c3 = pl.cast(r64_m0, pl.UINT32)
                                if r64_round < 9:
                                    r64_key0 = r64_key0 + pl.const(0x9E3779B9, pl.UINT32)
                                    r64_key1 = r64_key1 + pl.const(0xBB67AE85, pl.UINT32)
                            r64_sample = (pl.cast(r64_c0, pl.UINT64) << 32) | pl.cast(r64_c1, pl.UINT64)
                            if r64_sample >= r64_cutoff:
                                r64_sample = (pl.cast(r64_c2, pl.UINT64) << 32) | pl.cast(r64_c3, pl.UINT64)
                            r64_counter = r64_counter + pl.const(1, pl.UINT64)
                        random_u64 = r64_sample % r64_limit
                        random_value = pl.cast(random_u64, pl.INT64)
                    if random_value < px:
                        sample_id = resid
                    else:
                        h = random_value
                        group_lo = pl.cast(0, pl.INT32)
                        group_hi = pl.cast(COMPACT_TOPK, pl.INT32)
                        if resid >= 0:
                            h = zq * pp - (zp * qx_end - random_value)
                            group_lo = pl.cast(-1, pl.INT32)
                            for level in pl.unroll(10):
                                if group_lo < 0:
                                    width = pl.cast(1 << level, pl.INT32)
                                    twice_width = pl.cast(2 * width, pl.INT32)
                                    left = pl.cast(resid // twice_width * twice_width, pl.INT32)
                                    if resid & width == 0:
                                        endpoint_hi_bound = left + twice_width
                                        endpoint_hi = pl.const(0, pl.INT64)
                                        if endpoint_hi_bound > 0:
                                            endpoint_hi_p = pl.simt.bitcast(pl.simt.load(p_out, (row, endpoint_hi_bound - 1), l1cache="uncache"), pl.UINT32)
                                            endpoint_hi_q = pl.simt.bitcast(pl.simt.load(q_out, (row, endpoint_hi_bound - 1), l1cache="uncache"), pl.UINT32)
                                            endpoint_hi = zq * pl.cast(endpoint_hi_p, pl.INT64) - zp * pl.cast(endpoint_hi_q, pl.INT64)
                                        if endpoint_hi > h:
                                            group_lo = left + width
                                            group_hi = left + twice_width
                                    else:
                                        endpoint_lo_bound = left
                                        endpoint_lo = pl.const(0, pl.INT64)
                                        if endpoint_lo_bound > 0:
                                            endpoint_lo_p = pl.simt.bitcast(pl.simt.load(p_out, (row, endpoint_lo_bound - 1), l1cache="uncache"), pl.UINT32)
                                            endpoint_lo_q = pl.simt.bitcast(pl.simt.load(q_out, (row, endpoint_lo_bound - 1), l1cache="uncache"), pl.UINT32)
                                            endpoint_lo = zq * pl.cast(endpoint_lo_p, pl.INT64) - zp * pl.cast(endpoint_lo_q, pl.INT64)
                                        if endpoint_lo <= h:
                                            group_lo = left
                                            group_hi = left + width
                        while group_hi - group_lo > 1:
                            mid = pl.cast((group_lo + group_hi) // 2, pl.INT32)
                            mid_height_bound = mid
                            mid_height = pl.const(0, pl.INT64)
                            if mid_height_bound > 0:
                                mid_height_p = pl.simt.bitcast(pl.simt.load(p_out, (row, mid_height_bound - 1), l1cache="uncache"), pl.UINT32)
                                mid_height_q = pl.simt.bitcast(pl.simt.load(q_out, (row, mid_height_bound - 1), l1cache="uncache"), pl.UINT32)
                                mid_height = zq * pl.cast(mid_height_p, pl.INT64) - zp * pl.cast(mid_height_q, pl.INT64)
                            if mid_height > h:
                                group_hi = mid
                            else:
                                group_lo = mid
                        sample_id = group_lo
                        accept = False
            else:
                r32_sequence = sequence
                r32_limit = total
                r32_cutoff = (~pl.const(0, pl.UINT32)) // r32_limit * r32_limit
                r32_sample = r32_cutoff
                r32_counter = pl.const(0, pl.UINT64)
                while r32_sample >= r32_cutoff:
                    r32_key0 = pl.cast(seed, pl.UINT32)
                    r32_key1 = pl.cast(seed >> 32, pl.UINT32)
                    r32_c0 = pl.cast(r32_counter, pl.UINT32)
                    r32_c1 = pl.cast(r32_counter >> 32, pl.UINT32)
                    r32_c2 = pl.cast(r32_sequence, pl.UINT32)
                    r32_c3 = pl.cast(r32_sequence >> 32, pl.UINT32)
                    for r32_round in pl.unroll(10):
                        r32_m0 = pl.cast(r32_c0, pl.UINT64) * pl.const(0xD2511F53, pl.UINT64)
                        r32_m1 = pl.cast(r32_c2, pl.UINT64) * pl.const(0xCD9E8D57, pl.UINT64)
                        r32_c0 = pl.cast(r32_m1 >> 32, pl.UINT32) ^ r32_c1 ^ r32_key0
                        r32_c1 = pl.cast(r32_m1, pl.UINT32)
                        r32_c2 = pl.cast(r32_m0 >> 32, pl.UINT32) ^ r32_c3 ^ r32_key1
                        r32_c3 = pl.cast(r32_m0, pl.UINT32)
                        if r32_round < 9:
                            r32_key0 = r32_key0 + pl.const(0x9E3779B9, pl.UINT32)
                            r32_key1 = r32_key1 + pl.const(0xBB67AE85, pl.UINT32)
                    r32_sample = r32_c0
                    if r32_sample >= r32_cutoff:
                        r32_sample = r32_c1
                    if r32_sample >= r32_cutoff:
                        r32_sample = r32_c2
                    if r32_sample >= r32_cutoff:
                        r32_sample = r32_c3
                    r32_counter = r32_counter + pl.const(1, pl.UINT64)
                target_u32 = r32_sample % r32_limit
                fresh_lo = pl.const(0, pl.INT32)
                fresh_hi = pl.const(COMPACT_TOPK, pl.INT32)
                for fresh_step in pl.range(11):
                    if fresh_lo < fresh_hi:
                        fresh_mid = (fresh_lo + fresh_hi) // 2
                        fresh_value = pl.simt.bitcast(pl.simt.load(p_out, (row, fresh_mid), l1cache="uncache"), pl.UINT32)
                        if fresh_value <= target_u32:
                            fresh_lo = pl.cast(fresh_mid + 1, pl.INT32)
                        else:
                            fresh_hi = pl.cast(fresh_mid, pl.INT32)
                sample_id = fresh_lo
            pl.simt.store(selected, (row,), sample_id, l1cache="uncache")
            if verify_enabled:
                pl.simt.store(accepted, (row,), pl.cast(accept, pl.INT8), l1cache="uncache")
        # Fence SIMT GM stores and drain all pipes before kernel exit
        # (see hw-native-sys/pypto#3815).
        pl.simt.threadfence()
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return p_out, q_out, logprobs, selected, accepted, selected_draft_lp


@pl.jit.aiv
def lookup_aiv(
    indices: pl.Tensor,
    selected: pl.Tensor,
    tokens: pl.InOut[pl.Tensor],
    packed_output: pl.constexpr,
):
    block = pl.tile.get_block_idx()
    rows = pl.tensor.dim(indices, 0)
    stride = pl.tile.get_block_num() * COMPACT_LOOKUP_THREADS
    waves = (rows + stride - 1) // stride
    with pl.simt_scope(dims=(COMPACT_LOOKUP_THREADS, 1, 1)):
        thread = pl.simt.thread_idx(pl.simt.Axis.X)
        for wave in pl.range(waves):
            row = wave * stride + block * COMPACT_LOOKUP_THREADS + thread
            if row < rows:
                candidate = pl.simt.load(selected, (row,), l1cache="uncache")
                token = pl.cast(-1, pl.INT32)
                if candidate >= 0 and candidate < COMPACT_TOPK:
                    token = pl.simt.load(indices, (row, candidate), l1cache="uncache")
                if packed_output:
                    pl.simt.store(tokens, (row, 0), token, l1cache="uncache")
                    for col in pl.unroll(SAMPLED_IDS_PAD - 1):
                        pl.simt.store(tokens, (row, col + 1), pl.cast(0, pl.INT32), l1cache="uncache")
                else:
                    pl.simt.store(tokens, (row,), token, l1cache="uncache")
        # Pure-SIMT AIV kernels omit ptoas_auto_sync_tail(PIPE_ALL); drain SIMT
        # GM stores before exit so downstream tasks do not read stale heap data
        # (see hw-native-sys/pypto#3815).
        pl.simt.threadfence()
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return tokens


@pl.jit.inline(auto_scope=False)
def sample(
    logits: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    positions: pl.Tensor,
    sampled_ids: pl.Tensor,
):
    """Sample fresh tokens using the shared compact sampling kernels."""
    rows = pl.tensor.dim(logits, 0)
    value_buffer = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.FP32)
    index_buffer = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.INT32)
    workers = pl.min(rows, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="sample_topk"):
        values, indices = sample_topk(logits, value_buffer, index_buffer)
    p_cdf = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.INT32)
    q_cdf = pl.create_tensor([1, COMPACT_TOPK], dtype=pl.INT32)
    logprobs = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.FP32)
    selected = pl.create_tensor([rows], dtype=pl.INT32)
    accepted = pl.create_tensor([1], dtype=pl.INT8)
    no_verify = pl.create_tensor([1], dtype=pl.INT8)
    selected_draft_lp = pl.create_tensor([1], dtype=pl.FP32)
    with pl.spmd(workers, name_hint="fused_sampling"):
        _p_cdf, _q_cdf, _logprobs, picked, _accepted, _draft_lp = fused_sampling_aiv(
            values, temperatures, top_ps, top_ks, values, positions, positions, positions,
            seeds, positions, no_verify, p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp, False, 1,
        )
    lookup_tiles = (rows + COMPACT_LOOKUP_THREADS - 1) // COMPACT_LOOKUP_THREADS
    with pl.spmd(pl.min(lookup_tiles, workers), name_hint="sample_lookup"):
        sampled_ids = lookup_aiv(indices, picked, sampled_ids, True)
    return sampled_ids


@pl.jit.inline(auto_scope=False)
def _target_topk(
    logits: pl.Tensor,
    values: pl.Out[pl.Tensor],
    ids: pl.Out[pl.Tensor],
    workers: pl.Scalar[pl.INDEX],
    *,
    lm_head_logits: pl.constexpr,
):
    with pl.spmd(workers, name_hint="sample_topk"):
        if lm_head_logits:
            values, ids = sample_lm_head_topk(logits, values, ids)
        else:
            values, ids = sample_topk(logits, values, ids)
    return values, ids


@pl.jit.inline(auto_scope=False)
def dspark_rejection_sample(
    logits: pl.Tensor[[COMPACT_ROWS, VOCAB], pl.FP32],
    proposals: pl.Tensor,
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    positions: pl.Tensor[[COMPACT_ROWS], pl.INT32],
    token_pool: pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32],
    index_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32],
    prob_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32],
    sampled_ids: pl.Out[pl.Tensor[[COMPACT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    *,
    lm_head_logits: pl.constexpr,
):
    """Produce raw target decisions; decode_accept owns prefix and cache commit."""
    read_rows = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    is_verify = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT8)
    row_to_req = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    prepare_read_rows(proposals, active_widths, read_rows, is_verify, row_to_req)
    candidate = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    accepted = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT8)
    logprobs = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.FP32)
    selected = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    selected_draft_lp = pl.create_tensor([COMPACT_ROWS], dtype=pl.FP32)
    topk_values = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.FP32)
    target_ids = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.INT32)
    aligned = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.FP32)
    local = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    identity = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    outside = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    workers = pl.min(COMPACT_ROWS, pl.system.available_aiv_count())
    topk_values, target_ids = _target_topk(logits, topk_values, target_ids, workers, lm_head_logits=lm_head_logits)
    with pl.spmd(workers, name_hint="sample_remap"):
        aligned, local, identity, outside = sample_remap(index_pool, prob_pool, token_pool, read_rows,
                                                        target_ids, aligned, local, identity, outside)
    p_cdf = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.INT32)
    q_cdf = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.INT32)
    with pl.spmd(workers, name_hint="fused_sampling"):
        p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp = fused_sampling_aiv(
            topk_values, temperatures, top_ps, local, aligned, identity, local, outside,
            seeds, positions, is_verify, p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp, True, DECODE_SEQ,
        )
    lookup_tiles = (COMPACT_ROWS + COMPACT_LOOKUP_THREADS - 1) // COMPACT_LOOKUP_THREADS
    with pl.spmd(pl.min(lookup_tiles, workers), name_hint="sample_lookup"):
        candidate = lookup_aiv(target_ids, selected, candidate, False)
    with pl.spmd(workers, name_hint="compact_pack_decisions"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, COMPACT_ROWS, pl.tile.get_block_num()):
            out = pl.tile.full([1, SAMPLED_IDS_PAD], pl.INT32, 0)
            request = pl.read(row_to_req, [row])
            if request >= 0:
                pl.tile.write(out, [0, 0], pl.read(candidate, [row]))
                if pl.read(is_verify, [row]) != 0:
                    decision = pl.cast(-1, pl.INT32)
                    if pl.read(accepted, [row]) != 0:
                        decision = pl.cast(1, pl.INT32)
                    pl.tile.write(out, [0, 1], decision)
            pl.store(out, [row, 0], sampled_ids)
    return sampled_ids


def build_tensor_specs(temperature=None, top_k=None, top_p=None, *, dspark_fixture=False):
    import torch

    from golden import TensorSpec

    rng_fixture = (
        SAMPLE_ROWS >= 16 and not dspark_fixture
        and temperature is None and top_k is None and top_p is None
    )

    def init_logits():
        generator = torch.Generator().manual_seed(20260821)
        logits = torch.randn(SAMPLE_ROWS, VOCAB, generator=generator, dtype=torch.float32)
        logits[0, 7] = 20.0
        if SAMPLE_ROWS > 2:
            logits[2].zero_()
        if SAMPLE_ROWS > 3:
            logits[3].fill_(-1.0)
            logits[3, [17, 60000, VOCAB - 1]] = 1.0
        if SAMPLE_ROWS > 4:
            logits[4, 42] = 20.0
        if SAMPLE_ROWS > 5:
            logits[5, 0:1200] = 10.0
        if SAMPLE_ROWS > 6:
            logits[6] = torch.linspace(-1e-10, 1e-10, VOCAB)
            logits[6, 0] = 1.0
        if rng_fixture:
            logits[8:16].fill_(-100.0)
            logits[8:16, 17] = 0.0
            logits[8:16, 60000] = 1.0986122886681098
        return logits

    def repeat_rows(values, dtype):
        repeats = (SAMPLE_ROWS + len(values) - 1) // len(values)
        return torch.tensor(values, dtype=dtype).repeat(repeats)[:SAMPLE_ROWS]

    temperatures = temperature
    top_ks = top_k
    top_ps = top_p
    seeds = repeat_rows([1, 7, 19, 1234, 42, 99, 2026, 65537], torch.int64)
    positions = repeat_rows([0, 1, 17, 1024, 4, 55, 4096, 32767], torch.int32)
    if temperatures is None:
        temperatures = repeat_rows([0.0, 0.3, 0.7, 1.0, 0.0, 0.5, 1.3, 2.0], torch.float32)
    if top_ks is None:
        top_ks = repeat_rows([VOCAB, 1, 8, 32, 128, 1000, 4096, VOCAB], torch.int32)
    if top_ps is None:
        top_ps = repeat_rows([1.0, 0.9, 0.95, 0.5, 1.0, 0.99, 0.8, 0.999], torch.float32)
    if dspark_fixture:
        batch = SAMPLE_ROWS // DECODE_SEQ
        seeds = torch.arange(batch, dtype=torch.int64).repeat_interleave(DECODE_SEQ)
        temperatures = torch.where(seeds % 2 == 0, 0.7, 0.0)
        positions = torch.arange(DECODE_SEQ, dtype=torch.int32).repeat(batch)
        top_ks = -1
        top_ps = 1.0

    temperatures = torch.as_tensor(temperatures, dtype=torch.float32).expand(SAMPLE_ROWS).clone()
    top_ks = torch.as_tensor(top_ks, dtype=torch.int32).expand(SAMPLE_ROWS).clone()
    top_ps = torch.as_tensor(top_ps, dtype=torch.float32).expand(SAMPLE_ROWS).clone()
    if rng_fixture:
        # Keep the candidate order constant while varying the seed,
        # position, and probability of the two nonzero fixed-point masses.
        seeds[8:16] = torch.tensor([2, 3, 1, 2, 1, 9, 2, 5], dtype=torch.int64)
        temperatures[8:16] = torch.tensor([2.0, 1.0, 2.0, 1.0, 2.0, 0.5, 1.0, 2.0])
        top_ks[8:16] = -1
        top_ps[8:16] = 1.0
    low_temperature = temperatures < SAMPLING_EPS
    temperatures[low_temperature] = SAMPLING_EPS
    top_ks[low_temperature] = -1
    top_ps[low_temperature] = 1.0

    return [
        TensorSpec("logits", [SAMPLE_ROWS, VOCAB], torch.float32, init_value=init_logits),
        TensorSpec("temperatures", [SAMPLE_ROWS], torch.float32, init_value=temperatures),
        TensorSpec("top_ks", [SAMPLE_ROWS], torch.int32, init_value=top_ks),
        TensorSpec("top_ps", [SAMPLE_ROWS], torch.float32, init_value=top_ps),
        TensorSpec("seeds", [SAMPLE_ROWS], torch.int64, init_value=seeds),
        TensorSpec("positions", [SAMPLE_ROWS], torch.int32, init_value=positions),
        TensorSpec("sampled_ids", [SAMPLE_ROWS, SAMPLED_IDS_PAD], torch.int32),
    ]


def validate_sample(tensors):
    """Check fresh samples against the compact top-p/top-k support."""
    import torch

    logits = tensors["logits"]
    sampled = tensors["sampled_ids"]
    if bool(sampled[:, 1:].any()):
        raise ValueError("Fresh sampling must zero the decision padding")
    for row in range(logits.shape[0]):
        token = int(sampled[row, 0])
        temperature = float(tensors["temperatures"][row])
        top_k = int(tensors["top_ks"][row])
        top_p = float(tensors["top_ps"][row])
        if token < 0 or token >= VOCAB:
            raise ValueError(f"Invalid sampled token {token} at row {row}")
        candidates = torch.topk(logits[row], COMPACT_TOPK, sorted=True).values
        probabilities = torch.softmax((candidates - candidates[0]) / temperature, dim=0)
        p_limit = int((probabilities.cumsum(0) - probabilities <= top_p).sum())
        k_limit = min(top_k, COMPACT_TOPK) if top_k > 0 else COMPACT_TOPK
        limit = max(1, min(k_limit, p_limit))
        if logits[row, token] < candidates[limit - 1]:
            raise ValueError(f"Sampled token {token} outside top-p/top-k support at row {row}")
    print("[SAMPLE] Fresh sampling support passed.", flush=True)


def validate_seeded_sample(tensors):
    """Check Philox decisions on identical logits with two nonzero masses."""
    import torch

    def philox_first_word(seed, position):
        mask = (1 << 32) - 1
        sequence = (position * 3) & ((1 << 64) - 1)
        counter = (0, 0, sequence & mask, sequence >> 32)
        key = (seed & mask, (seed >> 32) & mask)
        for _ in range(10):
            a, b, c, d = counter
            m0 = a * 0xD2511F53
            m1 = c * 0xCD9E8D57
            counter = (m1 >> 32 ^ b ^ key[0], m1 & mask,
                       m0 >> 32 ^ d ^ key[1], m0 & mask)
            key = ((key[0] + 0x9E3779B9) & mask, (key[1] + 0xBB67AE85) & mask)
        return counter[0]

    candidates = torch.tensor([17, 60000])
    expected = [[], []]
    for row in range(8, 16):
        logits = tensors["logits"][row, candidates].double()
        temperature = float(tensors["temperatures"][row])
        probability = torch.softmax(logits / temperature, dim=0)
        word = philox_first_word(int(tensors["seeds"][row]), int(tensors["positions"][row]))
        # Fixture words lie below the quantized CDF total and away from
        # the two-candidate probability boundary.
        draw = word / COMPACT_SCALE
        for order in range(2):
            first = order
            second = 1 - order
            expected[order].append(int(candidates[first if draw < probability[first] else second]))
    actual = tensors["sampled_ids"][8:16, 0].tolist()
    # Equal input rows have the same native TopK order, which need not be
    # sorted. Accept either consistent candidate ordering.
    if actual not in expected:
        raise ValueError(f"Seeded fresh sampling mismatch: got {actual}, expected one of {expected}")
    print("[SAMPLE] Seeded stochastic decisions passed.", flush=True)


@pl.jit(auto_scope=False)
def sample_test(
    logits: pl.Tensor[[SAMPLE_ROWS, VOCAB], pl.FP32],
    temperatures: pl.Tensor[[SAMPLE_ROWS], pl.FP32],
    top_ks: pl.Tensor[[SAMPLE_ROWS], pl.INT32],
    top_ps: pl.Tensor[[SAMPLE_ROWS], pl.FP32],
    seeds: pl.Tensor[[SAMPLE_ROWS], pl.INT64],
    positions: pl.Tensor[[SAMPLE_ROWS], pl.INT32],
    sampled_ids: pl.Out[pl.Tensor[[SAMPLE_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
):
    pl.system.set_outer_calendar_hash(0)
    return sample(logits, temperatures, top_ks, top_ps, seeds, positions, sampled_ids)


@pl.jit(auto_scope=False)
def lm_head_topk_test(
    logits: pl.Tensor[[3, VOCAB], pl.FP32],
    values: pl.Out[pl.Tensor[[3, COMPACT_TOPK], pl.FP32]],
    ids: pl.Out[pl.Tensor[[3, COMPACT_TOPK], pl.INT32]],
):
    # One worker prefetches the next row's seed between scans.
    pl.system.set_outer_calendar_hash(0)
    return _target_topk(logits, values, ids, pl.cast(1, pl.INDEX), lm_head_logits=True)


def build_lm_head_topk_specs():
    """Exercise cutoff ties across vector boundaries and across shuffled pages."""
    import torch
    from golden import TensorSpec

    logits = torch.full((3, VOCAB), -32.0, dtype=torch.bfloat16)
    offsets = torch.arange(COMPACT_TOPK + 2)
    for row, (start, cutoff) in enumerate(((VOCAB - PAGE_TILE, 1.0), (PAGE_TILE, -4.0))):
        scores = cutoff + 1.0 + (offsets % 31) / 32
        scores[[63, 64, 127, 128, 129]] = cutoff
        logits[row, start:start + scores.numel()] = scores.bfloat16()
    # The first page visited changes from 6 for -32 to 20 for -64.
    logits[2, 0] = -64.0
    for page in (6, 20):
        start = page * PAGE_TILE
        logits[2, start:start + COMPACT_TOPK] = 1.0
    return [
        TensorSpec("logits", [3, VOCAB], torch.float32, logits.float()),
        TensorSpec("values", [3, COMPACT_TOPK], torch.float32),
        TensorSpec("ids", [3, COMPACT_TOPK], torch.int32),
    ]


def golden_lm_head_topk(tensors):
    """Resolve cutoff ties and emit the winners in page visitation order."""
    import torch

    logits = tensors["logits"]
    # The first two rows have all contenders on one page in increasing ID order.
    ranked = torch.argsort(logits[:2], dim=1, descending=True, stable=True)
    single_page_ids = ranked[:, :COMPACT_TOPK].sort(dim=1).values
    # Page 20 fills the last row before any tied token on page 6 is visited.
    first_page_ids = 20 * PAGE_TILE + torch.arange(COMPACT_TOPK)
    ids = torch.cat((single_page_ids, first_page_ids[None, :]))
    tensors["ids"].copy_(ids)
    tensors["values"].copy_(logits.gather(1, ids))


@pl.jit(auto_scope=False)
def rejection_sample_test(
    logits: pl.Tensor[[COMPACT_ROWS, VOCAB], pl.FP32],
    proposals: pl.Tensor[[COMPACT_ROWS, SAMPLED_IDS_PAD], pl.INT32],
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    positions: pl.Tensor[[COMPACT_ROWS], pl.INT32],
    token_pool: pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32],
    index_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32],
    prob_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32],
    sampled_ids: pl.Out[pl.Tensor[[COMPACT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
):
    pl.system.set_outer_calendar_hash(0)
    return dspark_rejection_sample(logits, proposals, active_widths, temperatures, top_ps, seeds,
                                   positions, token_pool, index_pool, prob_pool, sampled_ids, lm_head_logits=False)


def build_rejection_specs():
    """Cover accepted, corrected, bonus and inactive rows with deterministic candidate distributions."""
    import torch
    from golden import TensorSpec

    rows = COMPACT_ROWS
    logits = torch.full((rows, VOCAB), -40.0)
    winners = torch.arange(rows) + 10000
    logits[torch.arange(rows), winners] = 10.0
    proposals = torch.full((rows, SAMPLED_IDS_PAD), -1, dtype=torch.int32)
    widths = torch.arange(DECODE_BATCH, dtype=torch.int32) % (DECODE_SEQ + 1)
    if DECODE_BATCH > 64:
        # Reversed slot assignment puts the last three proposal rows on request zero.
        widths[0] = DECODE_SEQ
    token_pool = torch.full((COMPACT_POOL_ROWS,), VOCAB - 1, dtype=torch.int32)
    index_pool = torch.arange(COMPACT_TOPK, dtype=torch.int32).repeat(COMPACT_POOL_ROWS, 1)
    index_pool[:, 0] = VOCAB - 1
    prob_pool = torch.full((COMPACT_POOL_ROWS, COMPACT_TOPK), -torch.inf)
    prob_pool[:, 0] = 0
    for req in range(DECODE_BATCH):
        slot = DECODE_BATCH - 1 - req
        for step in range(max(int(widths[req]) - 1, 0)):
            row = req * DECODE_SEQ + step
            physical = (slot + 1) * DSPARK_QUERY_WIDTH + step
            draft = int(winners[row]) + (row % 2) * 1000
            proposals[row, :3] = torch.tensor([draft, slot, physical], dtype=torch.int32)
            token_pool[physical] = draft
            index_pool[physical, 0] = draft
    return [
        TensorSpec("logits", [rows, VOCAB], torch.float32, logits),
        TensorSpec("proposals", list(proposals.shape), torch.int32, proposals),
        TensorSpec("active_widths", [DECODE_BATCH], torch.int32, widths),
        TensorSpec("temperatures", [DECODE_BATCH], torch.float32, 0.7),
        TensorSpec("top_ps", [DECODE_BATCH], torch.float32, 0.95),
        TensorSpec("seeds", [DECODE_BATCH], torch.int64, 71),
        TensorSpec("positions", [rows], torch.int32, torch.arange(rows, dtype=torch.int32)),
        TensorSpec("token_pool", [COMPACT_POOL_ROWS], torch.int32, token_pool),
        TensorSpec("index_pool", list(index_pool.shape), torch.int32, index_pool),
        TensorSpec("prob_pool", list(prob_pool.shape), torch.float32, prob_pool),
        TensorSpec("sampled_ids", [rows, SAMPLED_IDS_PAD], torch.int32),
    ]


def golden_rejection_sample(tensors):
    """Expected raw decisions for single-token target and draft distributions."""
    decisions = tensors["sampled_ids"]
    decisions.zero_()
    winners = tensors["logits"].argmax(dim=1)
    for req, width in enumerate(tensors["active_widths"].tolist()):
        for step in range(width):
            row = req * DECODE_SEQ + step
            token = winners[row]
            decisions[row, 0] = token
            if step < width - 1:
                pool_row = tensors["proposals"][row, 2]
                decisions[row, 1] = 1 if tensors["token_pool"][pool_row] == token else -1


if __name__ == "__main__":
    import argparse
    import math

    from golden import run

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--rows", type=int, default=SAMPLE_ROWS)
    parser.add_argument("--decode-batch", type=int, default=DECODE_BATCH, help="Requests per rank for DSpark rejection")
    parser.add_argument("--decode-seq", type=int, default=DECODE_SEQ, help="Verification positions per request (K + 1)")
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--enable-chip-swimlane", nargs="?", const=1, type=int, choices=(1, 2, 3, 4), default=0)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--dspark-fixture", action="store_true", help="Use the DSpark decode smoke sampling parameters")
    parser.add_argument("--rejection", action="store_true", help="Validate DSpark rejection sampling")
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    args = parser.parse_args()

    if args.rows != SAMPLE_ROWS:
        parser.error(f"--rows has conflicting values; the entry compiled {SAMPLE_ROWS} rows")
    overrides = (args.temperature, args.top_k, args.top_p)
    if args.dspark_fixture and (SAMPLE_ROWS % DECODE_SEQ != 0 or any(value is not None for value in overrides)):
        parser.error("--dspark-fixture requires complete decode requests and default sampling parameters")
    if args.temperature is not None and not math.isfinite(args.temperature):
        parser.error(f"--temperature must be finite, got {args.temperature}")
    if args.temperature is not None and args.temperature < 0.0:
        parser.error(f"--temperature must be non-negative, got {args.temperature}")
    if args.top_p is not None and not 0.0 < args.top_p <= 1.0:
        parser.error(f"--top-p must be in (0, 1], got {args.top_p}; 1.0 disables nucleus filtering")
    cases = []
    if not args.rejection:
        specs = build_tensor_specs(args.temperature, args.top_k, args.top_p, dspark_fixture=args.dspark_fixture)
        cases.append((sample_test, specs, None))
    elif args.dspark_fixture or any(value is not None for value in overrides):
        parser.error("--rejection uses its own sampling fixture")

    uses_custom_inputs = args.dspark_fixture or any(value is not None for value in overrides)
    uses_artifact = args.runtime_dir or args.golden_data or args.save_data
    if args.rejection or not (uses_custom_inputs or uses_artifact):
        cases.append((rejection_sample_test, build_rejection_specs(), golden_rejection_sample))
    if not (args.rejection or uses_custom_inputs or uses_artifact):
        cases.append((lm_head_topk_test, build_lm_head_topk_specs(), golden_lm_head_topk))

    for fn, specs, golden_fn in cases:
        result = run(
            a5_default_runtime="host_build_graph",
            fn=fn,
            specs=specs,
            golden_fn=golden_fn,
            golden_data=args.golden_data,
            save_data=args.save_data,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            config=dict(
                backend_type=args.platform,
                execution_mode=False,
                device_id=args.device,
                enable_chip_swimlane=args.enable_chip_swimlane,
            ),
            rtol=0,
            atol=0,
            return_tensors=fn is sample_test,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
        if fn is sample_test and not args.compile_only:
            validate_sample(result.tensors)
            if SAMPLE_ROWS >= 16 and not uses_custom_inputs and args.golden_data is None:
                validate_seeded_sample(result.tensors)
