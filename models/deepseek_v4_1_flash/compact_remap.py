# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Align DSpark draft log probabilities to target TopK IDs and sum the excluded mass."""

import pypto.language as pl

from config import FLASH as M

# model config
VOCAB = M.vocab_size
TOPK = 1024

# tiling
LANES_TILE = 64
VOCAB_TILE = ((VOCAB + 3 * LANES_TILE - 1) // (3 * LANES_TILE)) * LANES_TILE

NEG_INF = float("-inf")
MISSING = 0xFFFFFFFF  # UINT32 max becomes -1 when read as INT32.
MASS_SCALE = 2147483648.0
LOAD_POLICY = pl.CachePolicy.NORMAL_FIRST_VICTIM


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
        read_rows, [0], [(rows + 7) // 8 * 8], valid_shape=[rows], target_memory=pl.Mem.Vec, cache=LOAD_POLICY
    )
    tokens = pl.tile.load(
        draft_tokens, [0], [(pool_rows + 7) // 8 * 8], valid_shape=[pool_rows], target_memory=pl.Mem.Vec, cache=LOAD_POLICY
    )
    for row in pl.range(block, rows, workers):
        target = pl.tile.load(target_ids, [row, 0], [1, TOPK], target_memory=pl.Mem.Vec, cache=LOAD_POLICY)
        source_row = pl.tile.read(sources, [row])
        source = pl.cast(source_row, pl.INDEX)
        draft = pl.tile.load(draft_ids, [source, 0], [1, TOPK], target_memory=pl.Mem.Vec, cache=LOAD_POLICY)
        logs = pl.tile.load(draft_lp, [source, 0], [1, TOPK], target_memory=pl.Mem.Vec, cache=LOAD_POLICY)
        token = pl.tile.read(tokens, [source])
        target = pl.reshape(target, [TOPK])
        draft = pl.reshape(draft, [TOPK])
        logs = pl.reshape(logs, [TOPK])
        mapped = pl.tile.create([TOPK], pl.FP32, pl.Mem.Vec)

        # Reuse the same UB pool for three disjoint vocabulary ranges.
        with pl.reg_scope(auto_sync=False):
            mask = pl.reg.full_mask(lanes=LANES_TILE)
            blank = pl.reg.broadcast(NEG_INF, lanes=LANES_TILE, dtype=pl.FP32)
            missing = pl.reg.broadcast(MISSING, lanes=LANES_TILE, dtype=pl.UINT32)
            best = missing
            # Keep each final scatter outside the loop. Full 16-trip loops lose matches on A5.
            for band in pl.unroll(3):
                shift = pl.cast(-band * VOCAB_TILE, pl.INT32)
                for i in pl.hardware_loop(TOPK // LANES_TILE - 1):
                    offset = i * LANES_TILE
                    query = pl.reg.load(target, offset, lanes=LANES_TILE)
                    if band == 0:
                        pos = pl.reg.index_gen(pl.cast(offset, pl.UINT32), lanes=LANES_TILE, dtype=pl.UINT32)
                        match = pl.reg.compares(query, token, mask, predicate="eq")
                        candidate = pl.reg.select(match, pos, missing)
                        best = pl.reg.minimum(best, candidate, mask)
                    clear = query
                    if band > 0:
                        clear = pl.reg.adds(query, shift, mask)
                    clear_idx = pl.reg.interpret_cast(clear, dtype=pl.UINT32)
                    clear_mask = pl.reg.compares(clear_idx, VOCAB_TILE, mask, predicate="lt")
                    _cleared = pl.reg.scatter(pool, clear_idx, blank, clear_mask)
                offset = TOPK - LANES_TILE
                query = pl.reg.load(target, offset, lanes=LANES_TILE)
                if band == 0:
                    pos = pl.reg.index_gen(pl.cast(offset, pl.UINT32), lanes=LANES_TILE, dtype=pl.UINT32)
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

                for j in pl.hardware_loop(TOPK // LANES_TILE - 1):
                    draft_pos = j * LANES_TILE
                    key = pl.reg.load(draft, draft_pos, lanes=LANES_TILE)
                    value = pl.reg.load(logs, draft_pos, lanes=LANES_TILE)
                    update = key
                    if band > 0:
                        update = pl.reg.adds(key, shift, mask)
                    update_idx = pl.reg.interpret_cast(update, dtype=pl.UINT32)
                    update_mask = pl.reg.compares(update_idx, VOCAB_TILE, mask, predicate="lt")
                    _updated = pl.reg.scatter(pool, update_idx, value, update_mask)
                draft_pos = TOPK - LANES_TILE
                key = pl.reg.load(draft, draft_pos, lanes=LANES_TILE)
                value = pl.reg.load(logs, draft_pos, lanes=LANES_TILE)
                update_last = key
                if band > 0:
                    update_last = pl.reg.adds(key, shift, mask)
                update_idx = pl.reg.interpret_cast(update_last, dtype=pl.UINT32)
                update_mask = pl.reg.compares(update_idx, VOCAB_TILE, mask, predicate="lt")
                _updated = pl.reg.scatter(pool, update_idx, value, update_mask)
                pl.reg.mem_bar("VST_VLD")

                for k in pl.hardware_loop(TOPK // LANES_TILE):
                    target_pos = k * LANES_TILE
                    target_id = pl.reg.load(target, target_pos, lanes=LANES_TILE)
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

        aligned_row = pl.reshape(mapped, [1, TOPK])
        aligned = pl.tile.store(aligned_row, [row, 0], aligned, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)

        pl.tensor.write(identity, [row], pl.cast(row, pl.INT32), cache=pl.CachePolicy.DCACHE_BYPASS)

        # Accumulate differences of quantized probabilities modulo 2**32.
        with pl.reg_scope():
            full = pl.reg.full_mask(lanes=LANES_TILE)
            mass = pl.reg.broadcast(0, lanes=LANES_TILE, dtype=pl.UINT32)
            for v in pl.hardware_loop(TOPK // LANES_TILE):
                mass_offset = v * LANES_TILE
                raw_lp = pl.reg.load(logs, mass_offset, lanes=LANES_TILE)
                kept_lp = pl.reg.load(mapped, mass_offset, lanes=LANES_TILE)
                raw_prob = pl.reg.exp(raw_lp, full)
                kept_prob = pl.reg.exp(kept_lp, full)
                raw_scaled = pl.reg.muls(raw_prob, MASS_SCALE, full)
                kept_scaled = pl.reg.muls(kept_prob, MASS_SCALE, full)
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
