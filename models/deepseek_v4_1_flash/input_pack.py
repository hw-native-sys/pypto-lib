# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Token-embedding lookup, HC input packing and cache lengths for DeepSeek-V4.1 Flash."""

import pypto.language as pl

from config import FLASH as M, Q_START_DYN, T_DYN


# model config
D = M.hidden_size
HC_MULT = M.hc_mult


TOKEN_DYN = T_DYN
VOCAB_DYN = pl.dynamic("PACK_X_HC_VOCAB_DYN")

HIDDEN_TILE = 512
LENGTH_TILE = 128
QUERY_RANGE_TILE = 128
PAIR_THREADS = 64
OWNER_TILE = 1024

assert D % HIDDEN_TILE == 0


@pl.jit.inline(auto_scope=False)
def prepare_compressed_lens(
    position_ids: pl.Tensor[[TOKEN_DYN], pl.INT32],
    lengths: pl.Tensor[[TOKEN_DYN], pl.INT32],
    compression_shift: pl.constexpr,
    attention_output: pl.Tensor[[TOKEN_DYN, D], pl.BF16],
    local_attn_tokens: pl.Scalar[pl.INT32],
    max_token: pl.Scalar[pl.INDEX],
):
    """Derive compressed lengths and initialize the inactive attention rows."""
    rows = pl.tensor.dim(position_ids, 0)
    positions_row = pl.reshape(position_ids, [1, rows])
    lengths_row = pl.reshape(lengths, [1, rows])
    tiles = (rows + LENGTH_TILE - 1) // LENGTH_TILE
    workers = pl.max(1, pl.min(tiles, pl.system.available_aiv_count()))
    for worker in pl.spmd(workers, name_hint="prepare_compressed_lens"):
        stride = pl.tile.get_block_num() * LENGTH_TILE
        for row in pl.range(worker * LENGTH_TILE, rows, stride):
            tile_rows = pl.min(LENGTH_TILE, rows - row)
            positions = pl.load(positions_row, [0, row], [1, LENGTH_TILE], valid_shape=[1, tile_rows])
            visible = pl.add(positions, 1)
            compressed = pl.shrs(visible, compression_shift)
            pl.store(compressed, [0, row], lengths_row)
            tail_start = pl.max(row, local_attn_tokens)
            tail_end = pl.min(row + tile_rows, max_token)
            for tail_row in pl.range(tail_start, tail_end):
                zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
                pl.store(zero, [tail_row, 0], attention_output)
    return lengths


@pl.jit.incore(level=pl.Level.AIV)
def _window_owners(
    slots: pl.Tensor, encoder_count: pl.Scalar[pl.INT32], replay_count: pl.Scalar[pl.INT32],
    owners: pl.InOut[pl.Tensor], writers: pl.InOut[pl.Tensor],
):
    """Claim each physical slot for its last live row, independently per prefill stage."""
    worker = pl.tile.get_block_idx()
    stride = pl.tile.get_block_num() * PAIR_THREADS
    stages = pl.tensor.dim(writers, 0)
    rows = pl.tensor.dim(writers, 1)
    limit = pl.cast(pl.tensor.dim(owners, 1), pl.INT64)
    waves = (rows + stride - 1) // stride
    with pl.simt_scope(dims=(PAIR_THREADS, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        for stage in pl.range(stages):
            active = encoder_count
            if stage == 1:
                active = replay_count
            for wave in pl.range(waves):
                row = wave * stride + worker * PAIR_THREADS + tid
                if row < rows:
                    target = pl.cast(-1, pl.INT32)
                    index = pl.cast(row, pl.INT32)
                    if index < active:
                        slot = pl.simt.load(slots, (stage * rows + row,), l1cache="uncache")
                        if slot >= 0 and slot < limit:
                            target = pl.cast(slot, pl.INT32)
                            pl.simt.atomic_max(owners, (stage, target), index)
                    pl.simt.store(writers, (stage, row), target, l1cache="uncache")
        pl.simt.threadfence()
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return owners, writers


@pl.jit.incore(level=pl.Level.AIV)
def _window_writers(owners: pl.Tensor, writers: pl.InOut[pl.Tensor]):
    """Suppress earlier writes after every worker has finished claiming slots."""
    worker = pl.tile.get_block_idx()
    stride = pl.tile.get_block_num() * PAIR_THREADS
    stages = pl.tensor.dim(writers, 0)
    rows = pl.tensor.dim(writers, 1)
    waves = (rows + stride - 1) // stride
    with pl.simt_scope(dims=(PAIR_THREADS, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        for stage in pl.range(stages):
            for wave in pl.range(waves):
                row = wave * stride + worker * PAIR_THREADS + tid
                if row < rows:
                    slot = pl.simt.load(writers, (stage, row), l1cache="uncache")
                    if slot >= 0:
                        owner = pl.simt.load(owners, (stage, slot), l1cache="uncache")
                        if owner != pl.cast(row, pl.INT32):
                            pl.simt.store(writers, (stage, row), pl.cast(-1, pl.INT32), l1cache="uncache")
        pl.simt.threadfence()
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return writers


@pl.jit.inline(auto_scope=False)
def prepare_window_writers(
    slots: pl.Tensor, encoder_count: pl.Scalar[pl.INT32], replay_count: pl.Scalar[pl.INT32],
    cache_rows: pl.Scalar[pl.INDEX], writers: pl.Tensor,
):
    """Resolve flat, stage-major slots into one write map per stage shared across layers."""
    stages = pl.tensor.dim(writers, 0)
    rows = pl.tensor.dim(writers, 1)
    owners = pl.create_tensor([stages, cache_rows], dtype=pl.INT32)
    cores = pl.system.available_aiv_count()
    workers = pl.max(1, pl.min(cores, (cache_rows + OWNER_TILE - 1) // OWNER_TILE))
    with pl.spmd(workers, name_hint="clear_window_owners"):
        worker = pl.tile.get_block_idx()
        for start in pl.range(worker * OWNER_TILE, cache_rows, workers * OWNER_TILE):
            valid = pl.min(OWNER_TILE, cache_rows - start)
            empty = pl.tile.full([1, OWNER_TILE], dtype=pl.INT32, value=-1)
            for stage in pl.range(stages):
                pl.store(pl.set_validshape(empty, 1, valid), [stage, start], owners)
    lanes = pl.min(cores, (rows + PAIR_THREADS - 1) // PAIR_THREADS)
    with pl.spmd(lanes, name_hint="window_owners"):
        last, targets = _window_owners(slots, encoder_count, replay_count, owners, writers)
    with pl.spmd(lanes, name_hint="window_writers"):
        resolved = _window_writers(last, targets)
    return resolved


@pl.jit.inline(auto_scope=False)
def prefill_validation_bucket(
    rows: pl.Scalar[pl.INDEX], queries: pl.Scalar[pl.INT32], tokens: pl.Scalar[pl.INT32],
    history_slots: pl.Tensor, main_slots: pl.Tensor,
):
    """Key standalone attention by local padding, live rows and KV staging work."""
    bucket = pl.cast(rows, pl.UINT64)
    bucket = bucket * 1315423911 + pl.cast(queries, pl.UINT64)
    bucket = bucket * 1315423911 + pl.cast(tokens, pl.UINT64)
    bucket = bucket * 1315423911 + pl.cast(pl.tensor.dim(history_slots, 0), pl.UINT64)
    return bucket * 1315423911 + pl.cast(pl.tensor.dim(main_slots, 0), pl.UINT64)


@pl.jit.inline(auto_scope=False)
def standalone_window_writers(slots: pl.Tensor[[T_DYN], pl.INT64], active: pl.Scalar[pl.INT32], cache: pl.Tensor):
    """Resolve the single CP1 stage against its physical window cache."""
    cache_rows = pl.tensor.dim(cache, 0) * pl.tensor.dim(cache, 1)
    writers = pl.create_tensor([1, pl.tensor.dim(slots, 0)], dtype=pl.INT32)
    if active > 0:
        _writers = prepare_window_writers(slots, active, active, cache_rows, writers)
    return writers[0]


@pl.jit.incore(level=pl.Level.AIV)
def _compressed_rows(
    starts: pl.Tensor, positions: pl.Tensor, requests: pl.Tensor, table: pl.Tensor,
    slots: pl.Tensor, rope_ids: pl.Tensor, offsets: pl.Tensor, blocks: pl.Scalar[pl.INT32],
    owners: pl.InOut[pl.Tensor], plan: pl.InOut[pl.Tensor],
):
    """Map each compressed row to a request, request offset, RoPE row and physical slot."""
    worker = pl.tile.get_block_idx()
    stride = pl.tile.get_block_num() * PAIR_THREADS
    rows = pl.tensor.dim(plan, 1)
    batches = pl.cast(pl.tensor.dim(table, 0), pl.INT32)
    limit = pl.cast(pl.tensor.dim(owners, 1), pl.INT64)
    waves = (rows + stride - 1) // stride
    with pl.simt_scope(dims=(PAIR_THREADS, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        for wave in pl.range(waves):
            row = wave * stride + worker * PAIR_THREADS + tid
            if row < rows:
                index = pl.cast(row, pl.INT32)
                lo = pl.cast(0, pl.INT32)
                hi = batches
                while lo < hi:
                    mid = pl.cast((lo + hi) // 2, pl.INT32)
                    boundary = pl.simt.load(offsets, (mid + 1,), l1cache="uncache")
                    if index < boundary:
                        hi = mid
                    else:
                        lo = mid + pl.const(1, pl.INT32)
                request = pl.cast(-1, pl.INT32)
                relative = pl.cast(0, pl.INT32)
                angle = pl.cast(0, pl.INT32)
                target = pl.cast(-1, pl.INT32)
                if lo < batches:
                    start = pl.simt.load(starts, (lo,), l1cache="uncache")
                    base = pl.simt.load(offsets, (lo,), l1cache="uncache")
                    prefix = pl.simt.load(positions, (start,), l1cache="uncache")
                    block = pl.simt.load(table, (lo, 0), l1cache="uncache")
                    relative = index - base
                    token = pl.cast(start + 2 * relative + 1 - (prefix & 1), pl.INT32)
                    pos = pl.simt.load(positions, (token,), l1cache="uncache")
                    owner = pl.simt.load(requests, (token,), l1cache="uncache")
                    if block >= 0 and block < blocks and owner == lo and pos >= 0 and (pos & 1) == 1:
                        request = lo
                        angle = pl.simt.load(rope_ids, (token,), l1cache="uncache")
                        slot = pl.simt.load(slots, (token,), l1cache="uncache")
                        if slot >= 0 and slot < limit:
                            target = pl.cast(slot, pl.INT32)
                            pl.simt.atomic_max(owners, (0, target), index)
                pl.simt.store(plan, (0, row), request, l1cache="uncache")
                pl.simt.store(plan, (1, row), relative, l1cache="uncache")
                pl.simt.store(plan, (2, row), angle, l1cache="uncache")
                pl.simt.store(plan, (3, row), target, l1cache="uncache")
        pl.simt.threadfence()
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return owners, plan


@pl.jit.incore(level=pl.Level.AIV)
def _compressed_writers(owners: pl.Tensor, plan: pl.InOut[pl.Tensor]):
    """Share the last valid writer of each slot between the main and index caches."""
    worker = pl.tile.get_block_idx()
    stride = pl.tile.get_block_num() * PAIR_THREADS
    rows = pl.tensor.dim(plan, 1)
    waves = (rows + stride - 1) // stride
    with pl.simt_scope(dims=(PAIR_THREADS, 1, 1)):
        tid = pl.simt.thread_idx(pl.simt.Axis.X)
        for wave in pl.range(waves):
            row = wave * stride + worker * PAIR_THREADS + tid
            if row < rows:
                slot = pl.simt.load(plan, (3, row), l1cache="uncache")
                if slot >= 0:
                    owner = pl.simt.load(owners, (0, slot), l1cache="uncache")
                    if owner != pl.cast(row, pl.INT32):
                        pl.simt.store(plan, (3, row), pl.cast(-1, pl.INT32), l1cache="uncache")
        pl.simt.threadfence()
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return plan


@pl.jit.inline(auto_scope=False)
def prepare_c2a_metadata(
    starts: pl.Tensor, positions: pl.Tensor, requests: pl.Tensor, table: pl.Tensor, slots: pl.Tensor,
    rope_ids: pl.Tensor, count: pl.Scalar[pl.INT32], blocks: pl.Scalar[pl.INT32], cache_rows: pl.Scalar[pl.INDEX],
):
    """Prepare compact C2A metadata once per prefill. Each request can complete one carry-in pair."""
    batches = pl.tensor.dim(table, 0)
    capacity = pl.tensor.dim(positions, 0)
    pair_capacity = (pl.min(capacity, (capacity + batches) // 2) + 7) // 8 * 8
    plan = pl.create_tensor([4, pair_capacity], dtype=pl.INT32)
    prepared = pack_c2a_metadata(starts, positions, requests, table, slots, rope_ids, count, blocks, cache_rows, plan)
    return prepared


@pl.jit.inline(auto_scope=False)
def pack_c2a_metadata(
    starts: pl.Tensor, positions: pl.Tensor, requests: pl.Tensor, table: pl.Tensor, slots: pl.Tensor,
    rope_ids: pl.Tensor, count: pl.Scalar[pl.INT32], blocks: pl.Scalar[pl.INT32], cache_rows: pl.Scalar[pl.INDEX],
    plan: pl.Tensor,
):
    """Populate caller-owned rows shared by every C2A source layer."""
    batches = pl.tensor.dim(table, 0)
    pair_capacity = pl.tensor.dim(plan, 1)
    offsets = pl.create_tensor([batches + 1], dtype=pl.INT32)
    owners = pl.create_tensor([1, cache_rows], dtype=pl.INT32)
    cores = pl.system.available_aiv_count()
    workers = pl.max(1, pl.min(cores, (cache_rows + OWNER_TILE - 1) // OWNER_TILE))
    with pl.spmd(workers, name_hint="c2a_compressed_offsets"):
        worker = pl.tile.get_block_idx()
        if worker == 0:
            end = pl.cast(0, pl.INT32)
            pl.write(offsets, [0], end)
            for request in pl.range(batches):
                first = pl.read(starts, [request])
                stop = pl.min(count, pl.read(starts, [request + 1]))
                if first >= 0 and first < stop:
                    prefix = pl.read(positions, [first])
                    end = end + pl.cast((stop - first + (prefix & 1)) // 2, pl.INT32)
                pl.write(offsets, [request + 1], end)
        for start in pl.range(worker * OWNER_TILE, cache_rows, workers * OWNER_TILE):
            valid = pl.min(OWNER_TILE, cache_rows - start)
            empty = pl.tile.full([1, OWNER_TILE], dtype=pl.INT32, value=-1)
            pl.store(pl.set_validshape(empty, 1, valid), [0, start], owners)
    lanes = pl.min(cores, (pair_capacity + PAIR_THREADS - 1) // PAIR_THREADS)
    with pl.spmd(lanes, name_hint="compressed_rows"):
        last, packed = _compressed_rows(
            starts, positions, requests, table, slots, rope_ids, offsets, blocks, owners, plan,
        )
    with pl.spmd(lanes, name_hint="compressed_writers"):
        resolved = _compressed_writers(last, packed)
    return resolved


@pl.jit.inline(auto_scope=False)
def prepare_prefill_query_ranges(
    positions: pl.Tensor[[2, TOKEN_DYN], pl.INT32],
    replay: pl.Tensor[[TOKEN_DYN], pl.INT32],
    starts: pl.Tensor[[2, Q_START_DYN], pl.INT32],
    ranges: pl.Out[pl.Tensor],
    c2a_positions: pl.Out[pl.Tensor],
    encoder_count: pl.Scalar[pl.INT32],
    decoder_count: pl.Scalar[pl.INT32],
    capacity: pl.constexpr,
):
    """Write the CP1 encoder and replay ranges into the gathered KV rows."""
    tiles = (capacity + QUERY_RANGE_TILE - 1) // QUERY_RANGE_TILE
    workers = pl.min(tiles, pl.system.available_aiv_count())
    boundaries = pl.tensor.dim(starts, 1)
    replay_rows = pl.reshape(replay, [1, capacity])
    pair_positions = pl.reshape(c2a_positions, [1, capacity])
    range_rows = pl.reshape(ranges, [6, pl.tensor.dim(ranges, 2)])
    with pl.spmd(workers, name_hint="prefill_query_ranges"):
        worker = pl.tile.get_block_idx()
        first_end = pl.read(starts, [0, 1])
        for tile in pl.range(worker, tiles, workers):
            begin = tile * QUERY_RANGE_TILE
            width = pl.min(QUERY_RANGE_TILE, capacity - begin)
            rows = pl.tile.arange(pl.cast(begin, pl.INT32), [1, QUERY_RANGE_TILE], dtype=pl.INT32)
            encoder_live = pl.tile.cmps(rows, encoder_count, cmp_type=2)
            decoder_live = pl.tile.cmps(rows, decoder_count, cmp_type=2)
            pos = pl.load(positions, [0, begin], [1, QUERY_RANGE_TILE], valid_shape=[1, width])
            pos = pl.set_validshape(pl.tile.fillpad(pos), 1, QUERY_RANGE_TILE)
            valid_positions = pl.maximum(pos, 0)
            odd = pl.tile.cmps(pl.ands(valid_positions, 1), 1, cmp_type=0)
            pair_starts = pl.tile.select(odd, pl.sub(valid_positions, 1), 0)
            pair_starts = pl.tile.select(encoder_live, pair_starts, 0)
            pl.store(pl.set_validshape(pair_starts, 1, width), [0, begin], pair_positions)
            encoder_len = pl.shrs(pl.add(pos, 1), 1)
            encoder_len = pl.tile.select(encoder_live, encoder_len, 0)
            decoder_source = pl.tile.full([1, QUERY_RANGE_TILE], dtype=pl.INT32, value=-1)
            decoder_len = pl.tile.full([1, QUERY_RANGE_TILE], dtype=pl.INT32, value=0)
            if begin < decoder_count:
                source = pl.load(replay_rows, [0, begin], [1, QUERY_RANGE_TILE], valid_shape=[1, width])
                source = pl.set_validshape(source, 1, QUERY_RANGE_TILE)
                decoder_source = pl.tile.select(decoder_live, source, -1)
                safe_source = pl.maximum(decoder_source, 0)
                encoder_positions = pl.load(positions, [0, 0], [1, capacity])
                gather_scratch = pl.create_tile([1, QUERY_RANGE_TILE], dtype=pl.INT32)
                replay_positions = pl.tile.gather(encoder_positions, safe_source, gather_scratch)
                source_valid = pl.tile.cmps(decoder_source, 0, cmp_type=2)
                decoder_len = pl.tile.select(source_valid, 0, pl.add(replay_positions, 1))

            zeros = pl.tile.full([1, QUERY_RANGE_TILE], dtype=pl.INT32, value=0)
            encoder_start = zeros
            decoder_start = zeros
            if first_end < encoder_count:
                # Use the full encoder spans even when a request contributes no replay rows.
                previous_end = pl.cast(0, pl.INT32)
                for request in pl.range(1, boundaries):
                    end = pl.read(starts, [0, request])
                    if end > previous_end and end < encoder_count:
                        visible = pl.read(positions, [0, end - 1]) + 1
                        encoder_before = pl.tile.cmps(rows, end, cmp_type=2)
                        decoder_before = pl.tile.cmps(decoder_source, end, cmp_type=2)
                        encoder_step = pl.add(zeros, pl.cast(visible // 2, pl.INT32))
                        decoder_step = pl.add(zeros, pl.cast(visible, pl.INT32))
                        encoder_offset = pl.tile.select(encoder_before, 0, encoder_step)
                        decoder_offset = pl.tile.select(decoder_before, 0, decoder_step)
                        encoder_start = pl.add(encoder_start, encoder_offset)
                        decoder_start = pl.add(decoder_start, decoder_offset)
                    previous_end = end

            encoder_start = pl.tile.select(encoder_live, encoder_start, 0)
            encoder_end = pl.add(encoder_start, encoder_len)
            decoder_end = pl.add(decoder_start, decoder_len)
            pl.store(pl.set_validshape(encoder_start, 1, width), [0, begin], range_rows)
            pl.store(pl.set_validshape(encoder_end, 1, width), [1, begin], range_rows)
            pl.store(pl.set_validshape(encoder_len, 1, width), [2, begin], range_rows)
            pl.store(pl.set_validshape(decoder_start, 1, width), [3, begin], range_rows)
            pl.store(pl.set_validshape(decoder_end, 1, width), [4, begin], range_rows)
            pl.store(pl.set_validshape(decoder_len, 1, width), [5, begin], range_rows)
    return ranges


@pl.jit.inline(auto_scope=False)
def pack_cp_prefill_inputs(
    input_ids: pl.Tensor, embed_weight: pl.Tensor, initial_pre: pl.Tensor, engram_ids: pl.Tensor,
    local_rows: pl.Tensor, residual: pl.Tensor, pre_mix: pl.Tensor, local_engram_ids: pl.Tensor,
    hash_cols: pl.constexpr,
):
    """Prepare initial HC residuals, coefficients and Engram IDs in CP query order."""
    local_count = pl.tensor.dim(local_rows, 0)
    global_count = pl.tensor.dim(input_ids, 0)
    vocab_rows = pl.tensor.dim(embed_weight, 0)
    hidden = pl.reshape(residual, [local_count * HC_MULT, D])
    global_hashes = pl.reshape(engram_ids, [2 * global_count, hash_cols])
    local_hashes = pl.reshape(local_engram_ids, [2 * local_count, hash_cols])
    workers = pl.max(1, pl.min(local_count, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="pack_cp_prefill_inputs"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, local_count, workers):
            source = pl.cast(pl.read(local_rows, [row]), pl.INDEX)
            if source >= 0:
                token = pl.read(input_ids, [source])
                token_row = pl.cast(pl.max(0, pl.min(token, vocab_rows - 1)), pl.INDEX)
                value = pl.load(embed_weight, [token_row, 0], [1, D])
                storage = pl.create_tile([HC_MULT, D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
                expanded = pl.tile.col_expand(storage, value)
                pl.store(expanded, [row * HC_MULT, 0], hidden)
                coeff = pl.load(initial_pre, [source, 0], [1, 8], valid_shape=[1, HC_MULT])
                pl.store(coeff, [row, 0], pre_mix)
                for bank in pl.range(2):
                    hashes = pl.load(global_hashes, [bank * global_count + source, 0], [1, hash_cols])
                    pl.store(hashes, [bank * local_count + row, 0], local_hashes)
            else:
                zeros = pl.tile.full([HC_MULT, D], dtype=pl.BF16, value=0.0)
                pl.store(zeros, [row * HC_MULT, 0], hidden)
                coeff_zero = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                pl.store(pl.set_validshape(coeff_zero, 1, HC_MULT), [row, 0], pre_mix)
                missing = pl.tile.full([1, hash_cols], dtype=pl.INT32, value=-1)
                pl.store(missing, [row, 0], local_hashes)
                pl.store(missing, [local_count + row, 0], local_hashes)


@pl.jit.inline
def pack_x_hc(
    input_ids: pl.Tensor[[TOKEN_DYN], pl.INT64],
    embed_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    x_hc: pl.Tensor[[TOKEN_DYN, HC_MULT, D], pl.BF16],
    active_rows: pl.Scalar[pl.INDEX],
    hidden_tile: pl.constexpr = HIDDEN_TILE,
) -> pl.Tensor[[TOKEN_DYN, HC_MULT, D], pl.BF16]:
    """Replicate live token embeddings across HC lanes and clear the padded rows."""
    token_count = pl.tensor.dim(input_ids, 0)
    vocab_rows = pl.tensor.dim(embed_weight, 0)
    x_hc_flat = pl.reshape(x_hc, [token_count * HC_MULT, D])
    tiles_per_row = D // hidden_tile
    work_items = token_count * tiles_per_row
    active_items = active_rows * tiles_per_row
    workers = pl.max(1, pl.min(work_items, pl.system.available_aiv_count()))
    for block in pl.spmd(workers, name_hint="pack_x_hc"):
        for work_idx in pl.range(block, active_items, pl.tile.get_block_num()):
            token_idx = work_idx // tiles_per_row
            hidden_offset = (work_idx % tiles_per_row) * hidden_tile
            token_id = pl.tensor.read(input_ids, [token_idx])
            safe_token_id = pl.max(pl.min(token_id, vocab_rows - 1), 0)
            token_row = pl.cast(safe_token_id, target_type=pl.INDEX)
            hidden_chunk = pl.load(embed_weight, [token_row, hidden_offset], [1, hidden_tile])
            storage = pl.create_tile([HC_MULT, hidden_tile], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            expanded = pl.tile.col_expand(storage, hidden_chunk)
            x_hc_row = token_idx * HC_MULT
            pl.store(expanded, [x_hc_row, hidden_offset], x_hc_flat)
        for work_idx in pl.range(active_items + block, work_items, pl.tile.get_block_num()):
            token_idx = work_idx // tiles_per_row
            hidden_offset = (work_idx % tiles_per_row) * hidden_tile
            zero = pl.tile.full([HC_MULT, hidden_tile], dtype=pl.BF16, value=0.0)
            pl.store(zero, [token_idx * HC_MULT, hidden_offset], x_hc_flat)
    return x_hc
