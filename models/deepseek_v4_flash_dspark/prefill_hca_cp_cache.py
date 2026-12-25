# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Publish owner-computed C128 cache rows for aligned CP prefill requests."""

import pypto.language as pl
import pypto.language.distributed as pld

from config import BLOCK_SIZE
from prefill_compressor_ratio128 import (
    COMPRESS_RATIO, COMPRESS_STATE_DIM, HEAD_DIM, HCA_STATE_BLOCK_SIZE,
    PREFILL_STATE_TILE, STATE_STORAGE_LEN, prefill_compressor_ratio128_projected,
)
from prefill_cp_token_allgather import COMM_ROW_TILE, TP_SIZE, _prefill_cp_projection_retire
from prefill_metadata import CHECKPOINTS_PER_TILE

COMPRESSED_COL = HEAD_DIM
STATE_COL = 2 * HEAD_DIM
STATE_WORDS = COMPRESS_STATE_DIM * 2
STATE_TAIL_PAGES = STATE_STORAGE_LEN // HCA_STATE_BLOCK_SIZE
OWNER_COMPACT_STATE = 1
OWNER_PAGED_STATE = 2
OWNER_RAW_PUT_TILE = 32
OWNER_CMP_PUT_TILE = 4
OWNER_PUT_STRIPES = 4


@pl.jit.inline(auto_scope=False)
def hca_owner_eligible(
    starts: pl.Tensor, checkpoints: pl.Tensor, positions: pl.Tensor,
    raw_slots: pl.Tensor, cmp_slots: pl.Tensor, state_slots: pl.Tensor, decision: pl.Tensor,
):
    """Validate replicated cache destinations and state tail pages."""
    total = pl.tensor.dim(positions, 0)
    pages = total // BLOCK_SIZE
    flags = pl.create_tensor([pages, 16], dtype=pl.INT32)
    page_workers = pl.min(pages, pl.system.available_aiv_count())
    with pl.spmd(page_workers, name_hint="hca_cp_owner_pages") as pages_tid:
        worker = pl.tile.get_block_idx()
        for page in pl.range(worker, pages, pl.tile.get_block_num()):
            begin = page * BLOCK_SIZE
            ok = pl.cast(1, pl.INT32)
            first_position = pl.read(positions, [0])
            if first_position < 0 or first_position % COMPRESS_RATIO != 0:
                ok = pl.cast(0, pl.INT32)
            raw_page = pl.read(raw_slots, [begin])
            if raw_page < 0 or raw_page % BLOCK_SIZE != 0:
                ok = pl.cast(0, pl.INT32)
            for prev in pl.range(page):
                if pl.read(raw_slots, [prev * BLOCK_SIZE]) == raw_page:
                    ok = pl.cast(0, pl.INT32)
            for offset in pl.range(BLOCK_SIZE):
                row = begin + offset
                if pl.read(positions, [row]) != first_position + row or pl.read(raw_slots, [row]) != raw_page + offset:
                    ok = pl.cast(0, pl.INT32)
                cmp = pl.read(cmp_slots, [row])
                if row % COMPRESS_RATIO == COMPRESS_RATIO - 1:
                    if cmp < 0:
                        ok = pl.cast(0, pl.INT32)
                    for prior in pl.range(COMPRESS_RATIO - 1, row, COMPRESS_RATIO):
                        if pl.read(cmp_slots, [prior]) == cmp:
                            ok = pl.cast(0, pl.INT32)
                else:
                    if cmp >= 0:
                        ok = pl.cast(0, pl.INT32)
            pl.write(flags, [page, 0], ok)
    state_pages = total // PREFILL_STATE_TILE * STATE_TAIL_PAGES
    state_flags = pl.create_tensor([state_pages, 16], dtype=pl.INT32)
    with pl.spmd(pl.min(state_pages, page_workers), name_hint="hca_cp_owner_state_pages") as state_pages_tid:
        worker = pl.tile.get_block_idx()
        for page in pl.range(worker, state_pages, pl.tile.get_block_num()):
            tile_end = (page // STATE_TAIL_PAGES + 1) * PREFILL_STATE_TILE
            row = tile_end - STATE_STORAGE_LEN + page % STATE_TAIL_PAGES * HCA_STATE_BLOCK_SIZE
            slot = pl.read(state_slots, [row])
            valid = pl.cast(slot >= 0 and slot % HCA_STATE_BLOCK_SIZE == 0, pl.INT32)
            for offset in pl.range(1, HCA_STATE_BLOCK_SIZE):
                if pl.read(state_slots, [row + offset]) != slot + offset:
                    valid = pl.cast(0, pl.INT32)

            final_row = total - 1 - (total - 1 - row) % STATE_STORAGE_LEN
            compact = pl.cast(slot == pl.read(state_slots, [final_row]), pl.INT32) * valid
            disjoint = valid
            for earlier in pl.range(page):
                earlier_end = (earlier // STATE_TAIL_PAGES + 1) * PREFILL_STATE_TILE
                earlier_row = earlier_end - STATE_STORAGE_LEN + earlier % STATE_TAIL_PAGES * HCA_STATE_BLOCK_SIZE
                if pl.read(state_slots, [earlier_row]) == slot:
                    disjoint = pl.cast(0, pl.INT32)
                    if earlier >= state_pages - STATE_TAIL_PAGES:
                        compact = pl.cast(0, pl.INT32)
            pl.write(state_flags, [page, 0], compact)
            pl.write(state_flags, [page, 1], disjoint)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="hca_cp_owner_plan", deps=[pages_tid, state_pages_tid]):
        plan_ok = pl.cast(1, pl.INT32)
        if pl.read(starts, [0]) != 0 or pl.read(starts, [1]) != total:
            plan_ok = pl.cast(0, pl.INT32)
        for tile in pl.range(total // PREFILL_STATE_TILE):
            for checkpoint in pl.range(CHECKPOINTS_PER_TILE):
                if pl.read(checkpoints, [0, tile, checkpoint]) != 0:
                    plan_ok = pl.cast(0, pl.INT32)
        for page in pl.range(pages):
            if pl.read(flags, [page, 0]) == 0:
                plan_ok = pl.cast(0, pl.INT32)
        compact_ok = plan_ok
        paged_ok = plan_ok
        for page in pl.range(state_pages):
            compact_ok = compact_ok * pl.read(state_flags, [page, 0])
            paged_ok = paged_ok * pl.read(state_flags, [page, 1])
        state_mode = paged_ok * pl.cast(OWNER_PAGED_STATE, pl.INT32)
        if compact_ok != 0:
            state_mode = pl.cast(OWNER_COMPACT_STATE, pl.INT32)
        pl.write(decision, [0], state_mode)


@pl.jit.inline(auto_scope=False)
def prepare_hca_owner_plan(
    local_rows: pl.Scalar[pl.INDEX],
    starts: pl.Tensor,
    checkpoints: pl.Tensor,
    positions: pl.Tensor,
    raw_slots: pl.Tensor,
    cmp_slots: pl.Tensor,
    state_slots: pl.Tensor,
    decision: pl.Tensor,
):
    """Select owner publication for one physical CP layout."""
    total = pl.tensor.dim(positions, 0)
    if (
        TP_SIZE > 1 and pl.tensor.dim(starts, 0) == 2
        and local_rows >= PREFILL_STATE_TILE and local_rows % PREFILL_STATE_TILE == 0
        and total == TP_SIZE * local_rows
        and STATE_STORAGE_LEN % HCA_STATE_BLOCK_SIZE == 0
    ):
        hca_owner_eligible(starts, checkpoints, positions, raw_slots, cmp_slots, state_slots, decision)
    else:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="hca_cp_owner_init"):
            pl.write(decision, [0], pl.cast(0, pl.INT32))
    return decision


@pl.jit.inline(auto_scope=False)
def hca_publish_owner_caches(
    raw: pl.Tensor, values: pl.Tensor, scores: pl.Tensor, checkpoints: pl.Tensor,
    ape: pl.Tensor, norm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, positions: pl.Tensor,
    raw_slots: pl.Tensor, cmp_slots: pl.Tensor, state_slots: pl.Tensor, state_table: pl.Tensor,
    raw_cache: pl.Tensor, cmp_cache: pl.Tensor, state: pl.Tensor,
    window: pl.InOut[pld.DistributedTensor], signal: pl.InOut[pld.DistributedTensor],
    group: pl.Scalar[pl.INT32], rank: pl.Scalar[pl.INT32], state_mode: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Pool this shard and publish raw KV, compressed KV and state tail pages."""
    local = pl.tensor.dim(raw, 0)
    total = pl.tensor.dim(positions, 0)
    base = local * rank
    starts = pl.create_tensor([2], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="hca_cp_owner_range"):
        pl.write(starts, [0], pl.cast(0, pl.INT32))
        pl.write(starts, [1], pl.cast(local, pl.INT32))
    rope_width = pl.tensor.dim(cos, 1)
    local_cos = pl.slice(cos, [local, rope_width], [base, 0])
    local_sin = pl.slice(sin, [local, rope_width], [base, 0])
    local_positions = pl.slice(positions, [local], [base])
    local_cmp = pl.slice(cmp_slots, [local], [base])
    local_state = pl.slice(state_slots, [local], [base])
    prefill_compressor_ratio128_projected(
        values, scores, starts, checkpoints, state, state_table, ape, norm, local_cos, local_sin,
        cmp_cache, local_positions, local_cmp, local_state,
    )

    cmp_flat = pl.reshape(cmp_cache, [pl.tensor.dim(cmp_cache, 0), HEAD_DIM])
    state_rows = pl.tensor.dim(state, 0) * HCA_STATE_BLOCK_SIZE
    state_flat = pl.reshape(state, [state_rows, COMPRESS_STATE_DIM])
    aiv_count = pl.system.available_aiv_count()
    local_cmp_rows = local // COMPRESS_RATIO
    cmp_packet = pl.create_tensor([local_cmp_rows, HEAD_DIM], dtype=pl.BF16)
    with pl.spmd(pl.min(local_cmp_rows, aiv_count), name_hint="hca_cp_owner_compressed") as cmp_tid:
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, local_cmp_rows, pl.tile.get_block_num()):
            src = pl.cast(pl.read(cmp_slots, [base + (row + 1) * COMPRESS_RATIO - 1]), pl.INDEX)
            value = pl.load(cmp_flat, [src, 0], [1, HEAD_DIM])
            pl.store(value, [row, 0], cmp_packet)

    state_local_pages = local // PREFILL_STATE_TILE * STATE_TAIL_PAGES
    state_group_pages = TP_SIZE * state_local_pages
    state_dst = rank * state_local_pages * HCA_STATE_BLOCK_SIZE
    publish_state = pl.cast(1, pl.INT32)
    compact_state = pl.cast(state_mode == OWNER_COMPACT_STATE, pl.INDEX)
    if state_mode == OWNER_COMPACT_STATE:
        state_local_pages = pl.cast(STATE_TAIL_PAGES, pl.INDEX)
        state_group_pages = pl.cast(STATE_TAIL_PAGES, pl.INDEX)
        state_dst = pl.cast(0, pl.INDEX)
        publish_state = pl.cast(rank == TP_SIZE - 1, pl.INT32)
    state_local_rows = state_local_pages * HCA_STATE_BLOCK_SIZE
    state_packet = pl.create_tensor([state_local_rows, STATE_WORDS], dtype=pl.BF16)
    with pl.spmd(pl.min(state_local_pages, aiv_count), name_hint="hca_cp_owner_pack_state") as state_tid:
        if publish_state > 0:
            worker = pl.tile.get_block_idx()
            for page in pl.range(worker, state_local_pages, pl.tile.get_block_num()):
                packet_row = page * HCA_STATE_BLOCK_SIZE
                tile_end = (page // STATE_TAIL_PAGES + 1) * PREFILL_STATE_TILE
                paged_row = base + tile_end - STATE_STORAGE_LEN + page % STATE_TAIL_PAGES * HCA_STATE_BLOCK_SIZE
                compact_row = total - STATE_STORAGE_LEN + packet_row
                token_row = paged_row + compact_state * (compact_row - paged_row)
                slot = pl.cast(pl.read(state_slots, [token_row]), pl.INDEX)
                tail_value = pl.load(state_flat, [slot, 0], [HCA_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM])
                pl.store(pl.reinterpret_view(tail_value, pl.BF16), [packet_row, 0], state_packet)

    packet_ready = pl.system.task_dummy(deps=[cmp_tid, state_tid])
    stripes = pl.min(OWNER_PUT_STRIPES, pl.max(1, aiv_count // TP_SIZE))
    raw_tiles = local // OWNER_RAW_PUT_TILE
    cmp_tiles = local_cmp_rows // OWNER_CMP_PUT_TILE
    state_tiles = state_local_rows // COMM_ROW_TILE
    with pl.spmd(
        pl.min(TP_SIZE * stripes, aiv_count), name_hint="hca_cp_owner_push",
        deps=[packet_ready], allow_early_resolve=True,
    ) as push_tid:
        worker = pl.tile.get_block_idx()
        for transfer in pl.range(worker, TP_SIZE * stripes, pl.tile.get_block_num()):
            peer = transfer // stripes
            stripe = transfer % stripes
            raw_begin = raw_tiles * stripe // stripes * OWNER_RAW_PUT_TILE
            raw_end = raw_tiles * (stripe + 1) // stripes * OWNER_RAW_PUT_TILE
            cmp_begin = cmp_tiles * stripe // stripes * OWNER_CMP_PUT_TILE
            cmp_end = cmp_tiles * (stripe + 1) // stripes * OWNER_CMP_PUT_TILE
            state_begin = state_tiles * stripe // stripes * COMM_ROW_TILE
            state_end = state_tiles * (stripe + 1) // stripes * COMM_ROW_TILE
            if raw_end > raw_begin:
                pld.tensor.put(
                    dst=window, peer=group + peer, src=raw,
                    dst_offsets=[base + raw_begin, 0], src_offsets=[raw_begin, 0],
                    shape=[raw_end - raw_begin, HEAD_DIM],
                    chunk_rows=OWNER_RAW_PUT_TILE, chunk_cols=HEAD_DIM, pipeline=True,
                )
            if cmp_end > cmp_begin:
                pld.tensor.put(
                    dst=window, peer=group + peer, src=cmp_packet,
                    dst_offsets=[base // COMPRESS_RATIO + cmp_begin, COMPRESSED_COL], src_offsets=[cmp_begin, 0],
                    shape=[cmp_end - cmp_begin, HEAD_DIM],
                    chunk_rows=OWNER_CMP_PUT_TILE, chunk_cols=HEAD_DIM, pipeline=True,
                )
            if publish_state > 0 and state_end > state_begin:
                pld.tensor.put(
                    dst=window, peer=group + peer, src=state_packet,
                    dst_offsets=[state_dst + state_begin, STATE_COL], src_offsets=[state_begin, 0],
                    shape=[state_end - state_begin, STATE_WORDS],
                    chunk_rows=COMM_ROW_TILE, chunk_cols=STATE_WORDS, pipeline=True,
                )
    # Complete every stripe before publishing a single epoch credit to each peer.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="hca_cp_owner_publish", deps=[push_tid]) as publish_tid:
        for peer in pl.range(TP_SIZE):
            if peer != rank:
                pld.system.notify(target=signal, peer=group + peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="hca_cp_owner_wait", deps=[packet_ready]) as arrival_tid:
        for peer in pl.range(TP_SIZE):
            if peer != rank:
                pld.system.defer_wait(signal=signal, offsets=[peer, 0], expected=pl.cast(1, pl.INT32), cmp=pld.WaitCmp.Ge)

    raw_pages = total // BLOCK_SIZE
    cmp_rows = total // COMPRESS_RATIO
    with pl.spmd(
        pl.min(raw_pages, aiv_count), name_hint="hca_cp_owner_raw_read", deps=[publish_tid, arrival_tid]
    ) as raw_done:
        worker = pl.tile.get_block_idx()
        for page in pl.range(worker, raw_pages, pl.tile.get_block_num()):
            first = page * BLOCK_SIZE
            slot = pl.cast(pl.read(raw_slots, [first]), pl.INDEX)
            rows = pl.load(window, [first, 0], [BLOCK_SIZE, HEAD_DIM])
            pl.store(pl.reshape(rows, [1, BLOCK_SIZE, 1, HEAD_DIM]), [slot // BLOCK_SIZE, 0, 0, 0], raw_cache)
    with pl.spmd(
        pl.min(cmp_rows, aiv_count), name_hint="hca_cp_owner_cmp_read", deps=[publish_tid, arrival_tid]
    ) as cmp_done:
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, cmp_rows, pl.tile.get_block_num()):
            slot = pl.cast(pl.read(cmp_slots, [(row + 1) * COMPRESS_RATIO - 1]), pl.INDEX)
            value = pl.load(window, [row, COMPRESSED_COL], [1, HEAD_DIM])
            pl.store(pl.reshape(value, [1, 1, 1, HEAD_DIM]), [slot, 0, 0, 0], cmp_cache)
    with pl.spmd(
        pl.min(state_group_pages, aiv_count), name_hint="hca_cp_owner_state_read", deps=[publish_tid, arrival_tid]
    ) as state_done:
        worker = pl.tile.get_block_idx()
        for page in pl.range(worker, state_group_pages, pl.tile.get_block_num()):
            packet_row = page * HCA_STATE_BLOCK_SIZE
            tile_end = (page // STATE_TAIL_PAGES + 1) * PREFILL_STATE_TILE
            paged_row = tile_end - STATE_STORAGE_LEN + page % STATE_TAIL_PAGES * HCA_STATE_BLOCK_SIZE
            compact_row = total - STATE_STORAGE_LEN + packet_row
            token_row = paged_row + compact_state * (compact_row - paged_row)
            slot = pl.cast(pl.read(state_slots, [token_row]), pl.INDEX)
            words = pl.load(window, [packet_row, STATE_COL], [HCA_STATE_BLOCK_SIZE, STATE_WORDS])
            pl.store(pl.reinterpret_view(words, pl.FP32), [slot, 0], state_flat)
    read_tid = pl.system.task_dummy(deps=[raw_done, cmp_done, state_done])
    return _prefill_cp_projection_retire(raw, signal, group, rank, read_tid, packet_ready, 0,
                                         "hca_cp_owner_ack", "hca_cp_owner_ack_wait", "hca_cp_owner_retire")
