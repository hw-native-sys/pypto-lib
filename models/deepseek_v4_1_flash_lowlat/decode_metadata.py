# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Prepare, publish, accept, and commit V4.1 DSpark decode state."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
import pypto.language.distributed as pld

from .config import (
    BLOCK_SIZE,
    C2A_STORAGE_ROWS,
    DECODE_BATCH,
    DECODE_SEQ,
    DSPARK_DRAFT_LAYERS,
    DSPARK_QUERY_WIDTH,
    MIN_DRAFT_TABLE_PAGES,
    MIN_WINDOW_TABLE_PAGES,
    FLASH,
    TABLE_DYN,
    TP_SIZE,
    VOCAB_PER_TP,
)
from .engram_sidecar import STATUS_OFFSET as ENGRAM_STATUS_OFFSET
from .lm_head import SAMPLED_IDS_PAD
from .sample import VOCAB, greedy_row_decision
from .tp_embedding import tp_embedding

# Dynamic shape variables.
ROPE_ROWS_DYN = pl.dynamic("DECODE_DSPARK_ROPE_ROWS_DYN")
WINDOW_TABLE_DYN = pl.dynamic("DSPARK_WINDOW_TABLE_DYN")
C2A_TABLE_DYN = pl.dynamic("DECODE_C2A_TABLE_DYN")
C1A_TABLE_DYN = pl.dynamic("DECODE_C1A_TABLE_DYN")

# model config
ROWS = DECODE_SEQ
STATE_VALID = 0
STATE_GENERATION = 1
STATE_ANCHOR = 2
STATE_COMMITTED = 3
STATE_DRAFT_COUNT = 4
STATE_LIMIT = 5
STATE_META_WIDTH = 6
STATE_PROPOSAL_FORMAT = 6
PROPOSAL_POINT_MASS = 0x44535001
STATE_PROPOSAL_START = 16
REJECTION_STATE_META_WIDTH = STATE_PROPOSAL_START + DSPARK_QUERY_WIDTH * VOCAB
PROPOSAL_COPY_TILE = 1280
STATE_TOKEN_WIDTH = ROWS
ROPE_HALF = FLASH.qk_rope_head_dim // 2
TARGET_ROWS = DECODE_BATCH * ROWS
D = FLASH.hidden_size
HC_MULT = FLASH.hc_mult
WINDOW = FLASH.sliding_window
MAIN_IN = DSPARK_DRAFT_LAYERS * D
QUERY_ROWS = DECODE_BATCH * DSPARK_QUERY_WIDTH

# tiling
PADDED_ROWS = (TARGET_ROWS + 15) // 16 * 16
PREPARE_STARTS = DECODE_BATCH + 1
ACCEPT_ROW_WORK = TARGET_ROWS + QUERY_ROWS


@pl.jit.inline(auto_scope=False)
def decode_prepare(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    state_tokens: pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64],
    state_meta: pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32],
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    embedding_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    window_table: pl.Tensor[[DECODE_BATCH, WINDOW_TABLE_DYN], pl.INT32],
    c2a_table: pl.Tensor[[DECODE_BATCH, C2A_TABLE_DYN], pl.INT32],
    c1a_table: pl.Tensor[[DECODE_BATCH, C1A_TABLE_DYN], pl.INT32],
    x_hc: pl.Tensor[[PADDED_ROWS, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[PADDED_ROWS, HC_MULT], pl.FP32],
    position_ids: pl.Tensor[[PADDED_ROWS], pl.INT32],
    request_ids: pl.Tensor[[PADDED_ROWS], pl.INT32],
    window_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    window_indices: pl.Tensor[[PADDED_ROWS, WINDOW], pl.INT32],
    c2a_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    c1a_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    query_starts: pl.Tensor[[DECODE_BATCH + 1], pl.INT32],
    logit_row_indices: pl.Tensor[[PADDED_ROWS], pl.INT32],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
):
    """Build target-row metadata with 64 AIV workers, then pack embeddings."""
    window_table.bind_dynamic(1, WINDOW_TABLE_DYN)
    c2a_table.bind_dynamic(1, C2A_TABLE_DYN)
    c1a_table.bind_dynamic(1, C1A_TABLE_DYN)
    padded_ids = pl.create_tensor([PADDED_ROWS], dtype=pl.INT64)
    table_pages = pl.tensor.dim(window_table, 1)
    c2a_pages = pl.tensor.dim(c2a_table, 1)
    c1a_pages = pl.tensor.dim(c1a_table, 1)
    flat_query_starts = pl.reshape(query_starts, [1, PREPARE_STARTS])
    flat_active_widths = pl.reshape(active_widths, [1, DECODE_BATCH])
    flat_logit_row_indices = pl.reshape(logit_row_indices, [1, PADDED_ROWS])
    flat_padded_ids = pl.reshape(padded_ids, [1, PADDED_ROWS])
    flat_position_ids = pl.reshape(position_ids, [1, PADDED_ROWS])
    flat_request_ids = pl.reshape(request_ids, [1, PADDED_ROWS])
    flat_window_slots = pl.reshape(window_slots, [1, PADDED_ROWS])
    flat_c2a_slots = pl.reshape(c2a_slots, [1, PADDED_ROWS])
    flat_c1a_slots = pl.reshape(c1a_slots, [1, PADDED_ROWS])
    for _core in pl.spmd(PADDED_ROWS, name_hint='decode_prepare'):
        for request in pl.range(_core, DECODE_BATCH + 1, PADDED_ROWS):
            element_query_starts = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(element_query_starts, [0, 0], pl.cast(request * ROWS, pl.INT32))
            pl.store(pl.set_validshape(element_query_starts, 1, 1), [0, request], flat_query_starts)
        for row in pl.range(_core, PADDED_ROWS, PADDED_ROWS):
            request = row // ROWS
            offset = row % ROWS
            active = row < TARGET_ROWS
            token = pl.cast(-1, pl.INT64)
            position = pl.cast(-1, pl.INT32)
            mapped_request = pl.cast(-1, pl.INT32)
            if active:
                width = pl.cast(0, pl.INT32)
                anchor = pl.cast(0, pl.INT32)
                slot = pl.read(slot_ids, [request])
                if slot >= 0 and slot < DECODE_BATCH:
                    valid = pl.read(state_meta, [slot, STATE_VALID])
                    generation = pl.read(state_meta, [slot, STATE_GENERATION])
                    expected = pl.read(generations, [request])
                    anchor = pl.read(state_meta, [slot, STATE_ANCHOR])
                    limit = pl.read(state_meta, [slot, STATE_LIMIT])
                    if valid == 1 and generation == expected and (anchor < limit):
                        count = pl.read(state_meta, [slot, STATE_DRAFT_COUNT])
                        count = pl.max(pl.min(count, DSPARK_QUERY_WIDTH), 0)
                        width = pl.cast(1, pl.INT32)
                        if anchor + count < limit:
                            width = pl.cast(count + 1, pl.INT32)
                if offset == 0:
                    element_active_widths = pl.tile.create([1, 8], pl.INT32)
                    pl.tile.write(element_active_widths, [0, 0], width)
                    pl.store(pl.set_validshape(element_active_widths, 1, 1), [0, request], flat_active_widths)
                if offset < width:
                    token = pl.read(state_tokens, [slot, offset])
                    position = pl.cast(anchor + offset, pl.INT32)
                    mapped_request = pl.cast(request, pl.INT32)
            logit_row = pl.cast(-1, pl.INT32)
            if mapped_request >= 0:
                logit_row = pl.cast(row, pl.INT32)
            element_logit_row_indices = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(element_logit_row_indices, [0, 0], logit_row)
            pl.store(pl.set_validshape(element_logit_row_indices, 1, 1), [0, row], flat_logit_row_indices)
            element_padded_ids = pl.tile.create([1, 4], pl.INT64)
            pl.tile.write(element_padded_ids, [0, 0], token)
            pl.store(pl.set_validshape(element_padded_ids, 1, 1), [0, row], flat_padded_ids)
            element_position_ids = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(element_position_ids, [0, 0], position)
            pl.store(pl.set_validshape(element_position_ids, 1, 1), [0, row], flat_position_ids)
            element_request_ids = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(element_request_ids, [0, 0], mapped_request)
            pl.store(pl.set_validshape(element_request_ids, 1, 1), [0, row], flat_request_ids)
            window_slot = pl.cast(-1, pl.INT64)
            c2a_slot = pl.cast(-1, pl.INT64)
            c1a_slot = pl.cast(-1, pl.INT64)
            if mapped_request >= 0 and position >= 0:
                page = position // BLOCK_SIZE
                if table_pages >= MIN_WINDOW_TABLE_PAGES:
                    physical = pl.read(window_table, [request, page % table_pages])
                    if physical >= 0:
                        window_slot = pl.cast(physical * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT64)
                if page < c1a_pages:
                    physical = pl.read(c1a_table, [request, page])
                    if physical >= 0:
                        c1a_slot = pl.cast(physical * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT64)
                compressed = position // 2
                if (position + 1) % 2 == 0 and compressed // C2A_STORAGE_ROWS < c2a_pages:
                    physical = pl.read(c2a_table, [request, compressed // C2A_STORAGE_ROWS])
                    if physical >= 0:
                        c2a_slot = pl.cast(physical * C2A_STORAGE_ROWS + compressed % C2A_STORAGE_ROWS, pl.INT64)
            element_window_slots = pl.tile.create([1, 4], pl.INT64)
            pl.tile.write(element_window_slots, [0, 0], window_slot)
            pl.store(pl.set_validshape(element_window_slots, 1, 1), [0, row], flat_window_slots)
            element_c2a_slots = pl.tile.create([1, 4], pl.INT64)
            pl.tile.write(element_c2a_slots, [0, 0], c2a_slot)
            pl.store(pl.set_validshape(element_c2a_slots, 1, 1), [0, row], flat_c2a_slots)
            element_c1a_slots = pl.tile.create([1, 4], pl.INT64)
            pl.tile.write(element_c1a_slots, [0, 0], c1a_slot)
            pl.store(pl.set_validshape(element_c1a_slots, 1, 1), [0, row], flat_c1a_slots)
            indices = pl.full([1, WINDOW], dtype=pl.INT32, value=-1)
            if mapped_request >= 0 and position >= 0:
                columns = pl.arange(0, [1, WINDOW], dtype=pl.INT32)
                visible_length = pl.min(position + 1, WINDOW)
                prefix = position - visible_length + 1
                positions = pl.add(columns, pl.cast(prefix, pl.INT32))
                for page in pl.range(prefix // BLOCK_SIZE, position // BLOCK_SIZE + 1):
                    if table_pages >= MIN_WINDOW_TABLE_PAGES:
                        physical = pl.read(window_table, [request, page % table_pages])
                        if physical >= 0:
                            lower = pl.cmp(positions, pl.cast(page * BLOCK_SIZE, pl.INT32), cmp_type=5)
                            upper = pl.cmp(positions, pl.cast((page + 1) * BLOCK_SIZE, pl.INT32), cmp_type=2)
                            page_mask = pl.mul(lower, upper)
                            visible = pl.cmp(columns, pl.cast(visible_length, pl.INT32), cmp_type=2)
                            mask = pl.mul(page_mask, visible)
                            slots = pl.add(positions, pl.cast((physical - page) * BLOCK_SIZE, pl.INT32))
                            delta = pl.sub(slots, indices)
                            indices = pl.add(indices, pl.mul(mask, delta))
            window_indices[row:row + 1, :] = indices
    tp_embedding(padded_ids, embedding_weight, x_hc, pre_mix,
                 mesh_window, mesh_signal, rank, 1, TARGET_ROWS)
    return x_hc, pre_mix, active_widths


@pl.jit.inline(auto_scope=False)
def _engram_prefetch_ready(
    engram_sidecar_state: pl.Tensor,
    check_engram_prefetch: pl.constexpr,
):
    ready = pl.cast(1, pl.INT32)
    if check_engram_prefetch:
        if (
            pl.read(engram_sidecar_state, [ENGRAM_STATUS_OFFSET]) == 0
            or pl.read(engram_sidecar_state, [ENGRAM_STATUS_OFFSET + 1]) == 0
        ):
            ready = pl.cast(0, pl.INT32)
    return ready


@pl.jit.inline(auto_scope=False)
def sync_engram_prefetch_status(
    engram_sidecar_state: pl.Tensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    signal_col: pl.constexpr = 8,
):
    """Reduce Engram prefetch readiness across all ranks before recurrent state writes."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="sync_engram_prefetch_status"):
        local_ok = _engram_prefetch_ready(engram_sidecar_state, True)
        # Encode 1 = failed, 2 = ready so 0 remains the unreceived sentinel.
        vote = local_ok + pl.cast(1, pl.INT32)
        for distance in pl.range(1, TP_SIZE):
            peer = pl.cast((rank + distance) % TP_SIZE, pl.INT32)
            pld.system.notify(
                target=mesh_signal, peer=peer, offsets=[rank, signal_col],
                value=vote, op=pld.NotifyOp.Set,
            )
        all_ok = local_ok
        for distance in pl.range(1, TP_SIZE):
            peer = pl.cast((rank + distance) % TP_SIZE, pl.INT32)
            pld.system.wait(
                signal=mesh_signal, offsets=[peer, signal_col],
                expected=pl.cast(1, pl.INT32), cmp=pld.WaitCmp.Ge,
            )
            peer_vote = pl.read(mesh_signal, [peer, signal_col], cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.write(mesh_signal, [peer, signal_col], pl.cast(0, pl.INT32))
            if peer_vote != 2:
                all_ok = pl.cast(0, pl.INT32)
        if all_ok == 0:
            pl.write(engram_sidecar_state, [ENGRAM_STATUS_OFFSET], pl.cast(0, pl.UINT64))
            pl.write(engram_sidecar_state, [ENGRAM_STATUS_OFFSET + 1], pl.cast(0, pl.UINT64))
    return engram_sidecar_state


@pl.jit.inline(auto_scope=False)
def decode_accept(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    sampled_ids: pl.Tensor[[DECODE_BATCH * ROWS, SAMPLED_IDS_PAD], pl.INT32],
    state_tokens: pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64],
    state_meta: pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32],
    accepted_ids: pl.Tensor[[DECODE_BATCH, ROWS], pl.INT32],
    accepted_counts: pl.Tensor[[DECODE_BATCH], pl.INT32],
    num_sampled: pl.Tensor[[DECODE_BATCH], pl.INT32],
    last_sampled: pl.Tensor[[DECODE_BATCH], pl.INT64],
    anchor_ids: pl.Tensor[[DECODE_BATCH], pl.INT64],
    first_query_positions: pl.Tensor[[DECODE_BATCH], pl.INT32],
    target_hidden_padded: pl.Tensor[[PADDED_ROWS, MAIN_IN], pl.BF16],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH, TABLE_DYN], pl.INT32],
    rope_cos_table: pl.Tensor[[ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    rope_sin_table: pl.Tensor[[ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, TARGET_ROWS], pl.INT64],
    context_rope_cos: pl.Tensor[[TARGET_ROWS, ROPE_HALF], pl.FP32],
    context_rope_sin: pl.Tensor[[TARGET_ROWS, ROPE_HALF], pl.FP32],
    query_rope_cos: pl.Tensor[[QUERY_ROWS, ROPE_HALF], pl.FP32],
    query_rope_sin: pl.Tensor[[QUERY_ROWS, ROPE_HALF], pl.FP32],
    markov_row_indices: pl.Tensor,
    greedy_winners: pl.Tensor, row_proposals: pl.Tensor, inline_verify: pl.constexpr,
    engram_sidecar_state: pl.Tensor = None,
    check_engram_prefetch: pl.constexpr = False,
):
    """Accept proposals by state-slot owner, then publish context and query rows in parallel."""
    block_tables.bind_dynamic(2, TABLE_DYN)
    rope_cos_table.bind_dynamic(0, ROPE_ROWS_DYN)
    rope_sin_table.bind_dynamic(0, ROPE_ROWS_DYN)
    original_anchors = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    table_blocks = pl.tensor.dim(block_tables, 2)
    rope_rows = pl.tensor.dim(rope_cos_table, 0)
    markov_capacity = pl.tensor.dim(markov_row_indices, 0)
    flat_markov_row_indices = pl.reshape(markov_row_indices, [1, markov_capacity])
    for _core in pl.spmd(DECODE_BATCH, name_hint='accept_state'):
        prefetch_ready = _engram_prefetch_ready(engram_sidecar_state, check_engram_prefetch)
        if _core == 0:
            if inline_verify:
                live = pl.min(TARGET_ROWS, pl.max(1, pl.read(active_widths, [0])))
                for row in pl.range(live):
                    token, flag = greedy_row_decision(greedy_winners, row_proposals, row)
                    decision_row = pl.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=0)
                    pl.write(decision_row, [0, 0], token)
                    pl.write(decision_row, [0, 1], flag)
                    sampled_ids[row:row + 1, :] = decision_row
            for start in pl.range(0, markov_capacity, 64):
                columns = pl.tile.arange(pl.cast(start, pl.INT32), [1, 64], dtype=pl.INT32)
                markov_mask = pl.tile.cmps(columns, pl.cast(QUERY_ROWS, pl.INT32), cmp_type=2)
                ids = pl.tile.select(markov_mask, columns, -1)
                markov_valid = pl.min(64, markov_capacity - start)
                pl.store(pl.set_validshape(ids, 1, markov_valid), [0, start], flat_markov_row_indices)
        for request in pl.range(DECODE_BATCH):
            owner = pl.cast(request, pl.INT32)
            owned_slot = pl.read(slot_ids, [request])
            if owned_slot >= 0 and owned_slot < DECODE_BATCH:
                owner = owned_slot
            if owner % DECODE_BATCH == _core:
                accepted = pl.cast(0, pl.INT32)
                anchor = pl.cast(0, pl.INT32)
                can_draft = pl.cast(0, pl.INT32)
                next_token = pl.cast(0, pl.INT64)
                slot = pl.cast(0, pl.INT32)
                slot = owned_slot
                width = pl.read(active_widths, [request])
                if slot >= 0 and slot < DECODE_BATCH and (width > 0) and (width <= ROWS):
                    meta_row = pl.load(state_meta, [slot, 0], [1, 8], [1, STATE_META_WIDTH])
                    valid = pl.read(meta_row, [0, STATE_VALID])
                    generation = pl.read(meta_row, [0, STATE_GENERATION])
                    expected = pl.read(generations, [request])
                    if valid == 1 and generation == expected and prefetch_ready == 1:
                        anchor = pl.read(meta_row, [0, STATE_ANCHOR])
                        limit = pl.read(meta_row, [0, STATE_LIMIT])
                        count = pl.read(meta_row, [0, STATE_DRAFT_COUNT])
                        count = pl.max(pl.min(count, width - 1), 0)
                        matched = pl.cast(0, pl.INT32)
                        still_matching = pl.cast(1, pl.INT32)
                        for offset in pl.range(DSPARK_QUERY_WIDTH):
                            if offset < count and still_matching == 1:
                                if inline_verify:
                                    _, decision = greedy_row_decision(greedy_winners, row_proposals, request * ROWS + offset)
                                else:
                                    decision = pl.read(sampled_ids, [request * ROWS + offset, 1])
                                if decision == 1:
                                    matched = pl.cast(offset + 1, pl.INT32)
                                else:
                                    still_matching = pl.cast(0, pl.INT32)
                        accepted = pl.cast(matched + 1, pl.INT32)
                        if inline_verify:
                            next_token = pl.cast(pl.read(greedy_winners, [request * ROWS + matched, 1]), pl.INT64)
                        else:
                            next_token = pl.cast(pl.read(sampled_ids, [request * ROWS + matched, 0]), pl.INT64)
                        element_state_tokens = pl.tile.create([1, 4], pl.INT64)
                        pl.tile.write(element_state_tokens, [0, 0], next_token)
                        pl.store(pl.set_validshape(element_state_tokens, 1, 1), [slot, 0], state_tokens)
                        element_state_meta = pl.tile.create([1, 8], pl.INT32)
                        pl.tile.write(element_state_meta, [0, 0], pl.cast(anchor + accepted, pl.INT32))
                        pl.store(pl.set_validshape(element_state_meta, 1, 1), [slot, STATE_ANCHOR], state_meta)
                        committed = pl.read(meta_row, [0, STATE_COMMITTED])
                        element_state_meta = pl.tile.create([1, 8], pl.INT32)
                        pl.tile.write(element_state_meta, [0, 0], pl.cast(committed + accepted, pl.INT32))
                        pl.store(pl.set_validshape(element_state_meta, 1, 1), [slot, STATE_COMMITTED], state_meta)
                        element_state_meta = pl.tile.create([1, 8], pl.INT32)
                        pl.tile.write(element_state_meta, [0, 0], pl.cast(0, pl.INT32))
                        pl.store(pl.set_validshape(element_state_meta, 1, 1), [slot, STATE_DRAFT_COUNT], state_meta)
                        if anchor + accepted + DSPARK_QUERY_WIDTH < limit:
                            can_draft = pl.cast(1, pl.INT32)
                pl.write(accepted_counts, [request], accepted)
                pl.write(num_sampled, [request], pl.cast(accepted * can_draft, pl.INT32))
                pl.write(last_sampled, [request], next_token)
                pl.write(anchor_ids, [request], next_token)
                first = pl.cast((anchor + accepted) * can_draft, pl.INT32)
                pl.write(first_query_positions, [request], first)
                pl.write(original_anchors, [request], anchor)
    for core in pl.spmd(64, name_hint='accept_rows'):
        for work in pl.range(core, ACCEPT_ROW_WORK, 64):
            if work < TARGET_ROWS:
                request = work // ROWS
                offset = work % ROWS
                accepted = pl.read(accepted_counts, [request])
                sampled = pl.read(num_sampled, [request])
                anchor = pl.read(original_anchors, [request])
                token = pl.cast(-1, pl.INT32)
                position = pl.cast(0, pl.INT32)
                if offset < accepted:
                    token = pl.read(sampled_ids, [work, 0])
                    position = pl.cast(anchor + offset, pl.INT32)
                ids_tile = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(ids_tile, [0, 0], token)
                pl.store(pl.set_validshape(ids_tile, 1, 1), [request, offset], accepted_ids)
                active = offset < accepted and sampled > 0 and (position >= 0) and (position < rope_rows)
                cos = pl.full([1, ROPE_HALF], dtype=pl.FP32, value=0.0)
                sin = pl.full([1, ROPE_HALF], dtype=pl.FP32, value=0.0)
                if active:
                    cos = rope_cos_table[position:position + 1, :]
                    sin = rope_sin_table[position:position + 1, :]
                context_rope_cos[work:work + 1, :] = cos
                context_rope_sin[work:work + 1, :] = sin
                for layer in pl.range(DSPARK_DRAFT_LAYERS):
                    context_slot = pl.cast(-1, pl.INT64)
                    if active and table_blocks >= MIN_DRAFT_TABLE_PAGES:
                        page = position // BLOCK_SIZE % table_blocks
                        physical = pl.read(block_tables, [layer, request, page])
                        if physical >= 0:
                            context_slot = pl.cast(physical * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT64)
                    slot_tile = pl.tile.create([1, 4], pl.INT64)
                    pl.tile.write(slot_tile, [0, 0], context_slot)
                    pl.store(pl.set_validshape(slot_tile, 1, 1), [layer, work], context_slots)
            else:
                row = work - TARGET_ROWS
                request = row // DSPARK_QUERY_WIDTH
                first = pl.read(first_query_positions, [request])
                position = pl.cast(first + row % DSPARK_QUERY_WIDTH, pl.INT32)
                active = first > 0 and position < rope_rows
                cos = pl.full([1, ROPE_HALF], dtype=pl.FP32, value=0.0)
                sin = pl.full([1, ROPE_HALF], dtype=pl.FP32, value=0.0)
                if active:
                    cos = rope_cos_table[position:position + 1, :]
                    sin = rope_sin_table[position:position + 1, :]
                query_rope_cos[row:row + 1, :] = cos
                query_rope_sin[row:row + 1, :] = sin
    return target_hidden_padded[:TARGET_ROWS, :]


@pl.jit.inline(auto_scope=False)
def decode_publish(
    local_x_hc: pl.Tensor[[PADDED_ROWS, HC_MULT, D], pl.FP32],
    local_pre_mix: pl.Tensor[[PADDED_ROWS, HC_MULT], pl.FP32],
    local_target_hidden: pl.Tensor[[PADDED_ROWS, MAIN_IN], pl.BF16],
    local_position_ids: pl.Tensor[[PADDED_ROWS], pl.INT32],
    local_request_ids: pl.Tensor[[PADDED_ROWS], pl.INT32],
    local_window_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    local_window_indices: pl.Tensor[[PADDED_ROWS, WINDOW], pl.INT32],
    local_c2a_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    local_c1a_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    local_query_starts: pl.Tensor[[DECODE_BATCH + 1], pl.INT32],
    x_hc: pl.Tensor[[PADDED_ROWS, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[PADDED_ROWS, HC_MULT], pl.FP32],
    target_hidden: pl.Tensor[[PADDED_ROWS, MAIN_IN], pl.BF16],
    position_ids: pl.Tensor[[PADDED_ROWS], pl.INT32],
    request_ids: pl.Tensor[[PADDED_ROWS], pl.INT32],
    window_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    window_indices: pl.Tensor[[PADDED_ROWS, WINDOW], pl.INT32],
    c2a_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    c1a_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    query_starts: pl.Tensor[[DECODE_BATCH + 1], pl.INT32],
):
    """Publish target backbone hidden states and decode metadata."""
    published_x = pl.reshape(x_hc, [PADDED_ROWS, HC_MULT * D])
    source_x = pl.reshape(local_x_hc, [PADDED_ROWS, HC_MULT * D])
    for block in pl.spmd(pl.min(PADDED_ROWS, PADDED_ROWS), name_hint="decode_publish"):
        for row in pl.range(block, PADDED_ROWS, PADDED_ROWS):
            hidden_tile = pl.load(source_x, [row, 0], [1, HC_MULT * D])
            pl.store(hidden_tile, [row, 0], published_x)
            if row < TARGET_ROWS:
                target_tile = pl.load(local_target_hidden, [row, 0], [1, MAIN_IN])
            else:
                target_tile = pl.tile.full([1, MAIN_IN], dtype=pl.BF16, value=0.0)
            pl.store(target_tile, [row, 0], target_hidden)
            indices_tile = pl.load(local_window_indices, [row, 0], [1, WINDOW])
            pl.store(indices_tile, [row, 0], window_indices)
        if block == 0:
            for metadata_row in pl.range(PADDED_ROWS):
                for stream in pl.range(HC_MULT):
                    value = pl.read(local_pre_mix, [metadata_row, stream])
                    pl.write(pre_mix, [metadata_row, stream], value)
                pl.write(position_ids, [metadata_row], pl.read(local_position_ids, [metadata_row]))
                pl.write(request_ids, [metadata_row], pl.read(local_request_ids, [metadata_row]))
                pl.write(window_slots, [metadata_row], pl.read(local_window_slots, [metadata_row]))
                pl.write(c2a_slots, [metadata_row], pl.read(local_c2a_slots, [metadata_row]))
                pl.write(c1a_slots, [metadata_row], pl.read(local_c1a_slots, [metadata_row]))
            for request in pl.range(DECODE_BATCH + 1):
                pl.write(query_starts, [request], pl.read(local_query_starts, [request]))


@pl.jit.inline
def prepare_rejection_proposals(
    slot_ids: pl.Tensor,
    generations: pl.Tensor,
    active_widths: pl.Tensor,
    state_tokens: pl.Tensor,
    state_meta: pl.Tensor,
    proposals: pl.Tensor,
):
    workers = pl.min(TARGET_ROWS, pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="dspark_rejection_proposals"):
        for row in pl.range(worker, TARGET_ROWS, workers):
            request = row // ROWS
            offset = row % ROWS
            pair = pl.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=-1)
            slot = pl.read(slot_ids, [request])
            width = pl.read(active_widths, [request])
            if slot >= 0 and slot < DECODE_BATCH and offset < width - 1:
                generation = pl.read(generations, [request])
                if pl.read(state_meta, [slot, STATE_GENERATION]) == generation:
                    draft = pl.read(state_tokens, [slot, offset + 1])
                    pl.write(pair, [0, 0], pl.cast(draft, pl.INT32))
                    pl.write(pair, [0, 1], pl.cast(slot, pl.INT32))
                    start = STATE_PROPOSAL_START + offset * VOCAB
                    if pl.read(state_meta, [slot, STATE_PROPOSAL_FORMAT]) == PROPOSAL_POINT_MASS:
                        start = pl.cast(-1, pl.INDEX)
                    pl.write(pair, [0, 2], pl.cast(start, pl.INT32))
            proposals[row : row + 1, :] = pair
    return proposals


@pl.jit.inline
def store_proposal_probs(
    slot_ids: pl.Tensor,
    generations: pl.Tensor,
    state_meta: pl.Tensor,
    proposal_probs: pl.Tensor,
    engram_sidecar_state: pl.Tensor = None,
    check_engram_prefetch: pl.constexpr = False,
):
    tiles = DSPARK_QUERY_WIDTH * VOCAB // PROPOSAL_COPY_TILE
    workers = pl.min(tiles, pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="dspark_store_proposal_probs"):
        prefetch_ready = _engram_prefetch_ready(engram_sidecar_state, check_engram_prefetch)
        for request in pl.range(DECODE_BATCH):
            slot = pl.read(slot_ids, [request])
            if slot >= 0 and slot < DECODE_BATCH:
                generation = pl.read(state_meta, [slot, STATE_GENERATION])
                expected = pl.read(generations, [request])
                valid = pl.read(state_meta, [slot, STATE_VALID])
                count = pl.read(state_meta, [slot, STATE_DRAFT_COUNT])
                anchor = pl.read(state_meta, [slot, STATE_ANCHOR])
                limit = pl.read(state_meta, [slot, STATE_LIMIT])
                if (
                    valid == 1
                    and generation == expected
                    and count == 0
                    and anchor + DSPARK_QUERY_WIDTH < limit
                    and prefetch_ready == 1
                ):
                    for tile in pl.range(worker, tiles, workers):
                        start = tile * PROPOSAL_COPY_TILE
                        probs = proposal_probs[request : request + 1, start : start + PROPOSAL_COPY_TILE]
                        words = pl.reinterpret_view(probs, pl.INT32)
                        dest = STATE_PROPOSAL_START + start
                        state_meta[slot : slot + 1, dest : dest + PROPOSAL_COPY_TILE] = words
    return state_meta


@pl.jit.inline
def store_greedy_proposal_probs(
    slot_ids: pl.Tensor, generations: pl.Tensor, state_meta: pl.Tensor, draft_ids: pl.Tensor,
    engram_sidecar_state: pl.Tensor = None,
    check_engram_prefetch: pl.constexpr = False,
):
    # The dense ABI writes each final tile directly to recurrent state.
    tiles_per_step = VOCAB // PROPOSAL_COPY_TILE
    tiles = DSPARK_QUERY_WIDTH * tiles_per_step
    workers = pl.min(tiles, pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="dspark_store_greedy_probs"):
        prefetch_ready = _engram_prefetch_ready(engram_sidecar_state, check_engram_prefetch)
        for request in pl.range(DECODE_BATCH):
            slot = pl.read(slot_ids, [request])
            if slot >= 0 and slot < DECODE_BATCH:
                valid = pl.read(state_meta, [slot, STATE_VALID])
                generation = pl.read(state_meta, [slot, STATE_GENERATION])
                expected = pl.read(generations, [request])
                count = pl.read(state_meta, [slot, STATE_DRAFT_COUNT])
                anchor = pl.read(state_meta, [slot, STATE_ANCHOR])
                limit = pl.read(state_meta, [slot, STATE_LIMIT])
                if (
                    valid == 1
                    and generation == expected
                    and count == 0
                    and anchor + DSPARK_QUERY_WIDTH < limit
                    and prefetch_ready == 1
                ):
                    for tile in pl.range(worker, tiles, workers):
                        step = tile // tiles_per_step
                        start = (tile % tiles_per_step) * PROPOSAL_COPY_TILE
                        token = pl.read(draft_ids, [request, step])
                        words = pl.full([1, PROPOSAL_COPY_TILE], dtype=pl.INT32, value=0)
                        if token >= start and token < start + PROPOSAL_COPY_TILE:
                            pl.write(words, [0, token - start], pl.cast(1065353216, pl.INT32))
                        dest = STATE_PROPOSAL_START + tile * PROPOSAL_COPY_TILE
                        state_meta[slot : slot + 1, dest : dest + PROPOSAL_COPY_TILE] = words
    return state_meta


@pl.jit.inline(auto_scope=False)
def commit_drafts(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    draft_ids: pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32],
    state_tokens: pl.InOut[pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    committed: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    compact: pl.Scalar[pl.BOOL],
    engram_sidecar_state: pl.Tensor = None,
    check_engram_prefetch: pl.constexpr = False,
):
    for _core in pl.spmd(1, name_hint="dspark_commit_drafts"):
        prefetch_ready = _engram_prefetch_ready(engram_sidecar_state, check_engram_prefetch)
        for request in pl.range(DECODE_BATCH):
            published = pl.cast(0, pl.INT32)
            slot = pl.read(slot_ids, [request])
            if slot >= 0 and slot < DECODE_BATCH:
                valid = pl.read(state_meta, [slot, STATE_VALID])
                generation = pl.read(state_meta, [slot, STATE_GENERATION])
                expected = pl.read(generations, [request])
                count = pl.read(state_meta, [slot, STATE_DRAFT_COUNT])
                anchor = pl.read(state_meta, [slot, STATE_ANCHOR])
                limit = pl.read(state_meta, [slot, STATE_LIMIT])
                if valid == 1 and generation == expected and count == 0 and prefetch_ready == 1:
                    if anchor + DSPARK_QUERY_WIDTH < limit:
                        for offset in pl.range(DSPARK_QUERY_WIDTH):
                            draft = pl.read(draft_ids, [request, offset])
                            pl.write(state_tokens, [slot, offset + 1], pl.cast(draft, pl.INT64))
                        if compact:
                            pl.write(state_meta, [slot, STATE_PROPOSAL_FORMAT], pl.cast(PROPOSAL_POINT_MASS, pl.INT32))
                        elif pl.read(state_meta, [slot, STATE_PROPOSAL_FORMAT]) == PROPOSAL_POINT_MASS:
                            pl.write(state_meta, [slot, STATE_PROPOSAL_FORMAT], pl.cast(0, pl.INT32))
                        pl.write(state_meta, [slot, STATE_DRAFT_COUNT], pl.cast(DSPARK_QUERY_WIDTH, pl.INT32))
                        published = pl.cast(1, pl.INT32)
            pl.write(committed, [request], published)
    return state_tokens, state_meta, committed


@pl.jit.inline(auto_scope=False)
def _run_prefetch_gate_case(
    slot_ids: pl.Tensor, generations: pl.Tensor, active_widths: pl.Tensor, sampled_ids: pl.Tensor,
    target_hidden_padded: pl.Tensor, block_tables: pl.Tensor, rope_cos_table: pl.Tensor, rope_sin_table: pl.Tensor,
    draft_ids: pl.Tensor, sidecar: pl.Tensor, tokens: pl.Tensor, meta: pl.Tensor,
    accepted_ids: pl.Tensor, num_sampled: pl.Tensor, last_sampled: pl.Tensor, anchor_ids: pl.Tensor,
    first_query: pl.Tensor, context_slots: pl.Tensor, context_cos: pl.Tensor, context_sin: pl.Tensor,
    query_cos: pl.Tensor, query_sin: pl.Tensor, markov_rows: pl.Tensor,
    accepted_counts_out: pl.Tensor, committed_out: pl.Tensor, case_idx: pl.constexpr,
):
    acc = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    comm = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    sidecar_u64 = pl.create_tensor([32], dtype=pl.UINT64)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="init_sidecar_status"):
        for bank in pl.range(2):
            val = pl.cast(pl.read(sidecar, [ENGRAM_STATUS_OFFSET + bank]), pl.UINT64)
            pl.write(sidecar_u64, [ENGRAM_STATUS_OFFSET + bank], val)
    _target_hidden = decode_accept(
        slot_ids, generations, active_widths, sampled_ids, tokens, meta,
        accepted_ids, acc, num_sampled, last_sampled, anchor_ids, first_query,
        target_hidden_padded, block_tables, rope_cos_table, rope_sin_table,
        context_slots, context_cos, context_sin, query_cos, query_sin,
        markov_rows, sampled_ids, sampled_ids, False,
        engram_sidecar_state=sidecar_u64, check_engram_prefetch=True,
    )
    meta = store_greedy_proposal_probs(
        slot_ids, generations, meta, draft_ids,
        engram_sidecar_state=sidecar_u64, check_engram_prefetch=True,
    )
    tokens, meta, comm = commit_drafts(
        slot_ids, generations, draft_ids, tokens, meta, comm, False,
        engram_sidecar_state=sidecar_u64, check_engram_prefetch=True,
    )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="record_gate_case"):
        for req in pl.range(DECODE_BATCH):
            pl.write(accepted_counts_out, [case_idx, req], pl.read(acc, [req]))
            pl.write(committed_out, [case_idx, req], pl.read(comm, [req]))


@pl.jit.inline(auto_scope=False)
def _run_stochastic_proposal_gate_case(
    slot_ids: pl.Tensor, generations: pl.Tensor, proposal_probs: pl.Tensor,
    sidecar: pl.Tensor, meta: pl.Tensor,
):
    sidecar_u64 = pl.create_tensor([32], dtype=pl.UINT64)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="init_stochastic_sidecar_status"):
        for bank in pl.range(2):
            val = pl.cast(pl.read(sidecar, [ENGRAM_STATUS_OFFSET + bank]), pl.UINT64)
            pl.write(sidecar_u64, [ENGRAM_STATUS_OFFSET + bank], val)
    meta = store_proposal_probs(
        slot_ids, generations, meta, proposal_probs,
        engram_sidecar_state=sidecar_u64, check_engram_prefetch=True,
    )
    return meta


@pl.jit
def prefetch_gate_test(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    bad_generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    sampled_ids: pl.Tensor[[TARGET_ROWS, SAMPLED_IDS_PAD], pl.INT32],
    target_hidden_padded: pl.Tensor[[PADDED_ROWS, MAIN_IN], pl.BF16],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH, MIN_DRAFT_TABLE_PAGES], pl.INT32],
    rope_cos_table: pl.Tensor[[64, ROPE_HALF], pl.FP32],
    rope_sin_table: pl.Tensor[[64, ROPE_HALF], pl.FP32],
    draft_ids: pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32],
    proposal_probs: pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH * VOCAB], pl.FP32],
    sidecar_fail0: pl.Tensor[[32], pl.INT64],
    sidecar_fail1: pl.Tensor[[32], pl.INT64],
    sidecar_ok: pl.Tensor[[32], pl.INT64],
    tokens_fail0: pl.InOut[pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]],
    meta_fail0: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    tokens_fail1: pl.InOut[pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]],
    meta_fail1: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    tokens_bad_gen: pl.InOut[pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]],
    meta_bad_gen: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    tokens_invalid: pl.InOut[pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]],
    meta_invalid: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    tokens_ok: pl.InOut[pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]],
    meta_ok: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    meta_stoch_fail0: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    meta_stoch_fail1: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    meta_stoch_ok: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    accepted_counts_out: pl.Out[pl.Tensor[[5, DECODE_BATCH], pl.INT32]],
    committed_out: pl.Out[pl.Tensor[[5, DECODE_BATCH], pl.INT32]],
):
    """Exercise Engram sidecar status gating on decode_accept, greedy/stochastic proposal storage, and commit_drafts."""
    accepted_ids = pl.create_tensor([DECODE_BATCH, ROWS], dtype=pl.INT32)
    num_sampled = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    last_sampled = pl.create_tensor([DECODE_BATCH], dtype=pl.INT64)
    anchor_ids = pl.create_tensor([DECODE_BATCH], dtype=pl.INT64)
    first_query = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    context_slots = pl.create_tensor([DSPARK_DRAFT_LAYERS, TARGET_ROWS], dtype=pl.INT64)
    context_cos = pl.create_tensor([TARGET_ROWS, ROPE_HALF], dtype=pl.FP32)
    context_sin = pl.create_tensor([TARGET_ROWS, ROPE_HALF], dtype=pl.FP32)
    query_cos = pl.create_tensor([QUERY_ROWS, ROPE_HALF], dtype=pl.FP32)
    query_sin = pl.create_tensor([QUERY_ROWS, ROPE_HALF], dtype=pl.FP32)
    markov_rows = pl.create_tensor([PADDED_ROWS], dtype=pl.INT32)
    _run_prefetch_gate_case(
        slot_ids, generations, active_widths, sampled_ids, target_hidden_padded, block_tables,
        rope_cos_table, rope_sin_table, draft_ids, sidecar_fail0, tokens_fail0, meta_fail0,
        accepted_ids, num_sampled, last_sampled, anchor_ids, first_query, context_slots,
        context_cos, context_sin, query_cos, query_sin, markov_rows, accepted_counts_out, committed_out, 0,
    )
    _run_prefetch_gate_case(
        slot_ids, generations, active_widths, sampled_ids, target_hidden_padded, block_tables,
        rope_cos_table, rope_sin_table, draft_ids, sidecar_fail1, tokens_fail1, meta_fail1,
        accepted_ids, num_sampled, last_sampled, anchor_ids, first_query, context_slots,
        context_cos, context_sin, query_cos, query_sin, markov_rows, accepted_counts_out, committed_out, 1,
    )
    _run_prefetch_gate_case(
        slot_ids, bad_generations, active_widths, sampled_ids, target_hidden_padded, block_tables,
        rope_cos_table, rope_sin_table, draft_ids, sidecar_ok, tokens_bad_gen, meta_bad_gen,
        accepted_ids, num_sampled, last_sampled, anchor_ids, first_query, context_slots,
        context_cos, context_sin, query_cos, query_sin, markov_rows, accepted_counts_out, committed_out, 2,
    )
    _run_prefetch_gate_case(
        slot_ids, generations, active_widths, sampled_ids, target_hidden_padded, block_tables,
        rope_cos_table, rope_sin_table, draft_ids, sidecar_ok, tokens_invalid, meta_invalid,
        accepted_ids, num_sampled, last_sampled, anchor_ids, first_query, context_slots,
        context_cos, context_sin, query_cos, query_sin, markov_rows, accepted_counts_out, committed_out, 3,
    )
    _run_prefetch_gate_case(
        slot_ids, generations, active_widths, sampled_ids, target_hidden_padded, block_tables,
        rope_cos_table, rope_sin_table, draft_ids, sidecar_ok, tokens_ok, meta_ok,
        accepted_ids, num_sampled, last_sampled, anchor_ids, first_query, context_slots,
        context_cos, context_sin, query_cos, query_sin, markov_rows, accepted_counts_out, committed_out, 4,
    )
    meta_stoch_fail0 = _run_stochastic_proposal_gate_case(
        slot_ids, generations, proposal_probs, sidecar_fail0, meta_stoch_fail0,
    )
    meta_stoch_fail1 = _run_stochastic_proposal_gate_case(
        slot_ids, generations, proposal_probs, sidecar_fail1, meta_stoch_fail1,
    )
    meta_stoch_ok = _run_stochastic_proposal_gate_case(
        slot_ids, generations, proposal_probs, sidecar_ok, meta_stoch_ok,
    )
    return (
        tokens_fail0, meta_fail0, tokens_fail1, meta_fail1,
        tokens_bad_gen, meta_bad_gen, tokens_invalid, meta_invalid, tokens_ok, meta_ok,
        meta_stoch_fail0, meta_stoch_fail1, meta_stoch_ok,
        accepted_counts_out, committed_out,
    )


def _prefetch_gate_inputs():
    import torch

    def make_meta(draft_count, *, valid=1):
        meta = torch.zeros((DECODE_BATCH, REJECTION_STATE_META_WIDTH), dtype=torch.int32)
        meta[:, STATE_VALID] = valid
        meta[:, STATE_GENERATION] = 1
        meta[:, STATE_ANCHOR] = 7
        meta[:, STATE_COMMITTED] = 7
        meta[:, STATE_DRAFT_COUNT] = draft_count
        meta[:, STATE_LIMIT] = 64
        meta[:, STATE_PROPOSAL_FORMAT] = PROPOSAL_POINT_MASS
        meta[:, STATE_PROPOSAL_START + 3] = 777
        return meta

    def make_sidecar(bank0, bank1):
        buf = torch.zeros((32,), dtype=torch.int64)
        buf[ENGRAM_STATUS_OFFSET] = bank0
        buf[ENGRAM_STATUS_OFFSET + 1] = bank1
        return buf

    sampled = torch.zeros((TARGET_ROWS, SAMPLED_IDS_PAD), dtype=torch.int32)
    sampled[0, 0] = 42
    sampled[0, 1] = 1
    sampled[1, 0] = 43
    tokens_init = torch.tensor([[11, 12, 13, 14, 15, 16]], dtype=torch.int64)
    proposal_probs = torch.zeros((DECODE_BATCH, DSPARK_QUERY_WIDTH * VOCAB), dtype=torch.float32)
    for step in range(DSPARK_QUERY_WIDTH):
        base = step * VOCAB
        proposal_probs[0, base + 7 + step] = 0.25
        proposal_probs[0, base + 19 + step] = 0.75
    return dict(
        slot_ids=torch.zeros((DECODE_BATCH,), dtype=torch.int32),
        generations=torch.ones((DECODE_BATCH,), dtype=torch.int32),
        bad_generations=torch.full((DECODE_BATCH,), 2, dtype=torch.int32),
        active_widths=torch.full((DECODE_BATCH,), 2, dtype=torch.int32),
        sampled_ids=sampled,
        target_hidden_padded=torch.zeros((PADDED_ROWS, MAIN_IN), dtype=torch.bfloat16),
        block_tables=torch.zeros((DSPARK_DRAFT_LAYERS, DECODE_BATCH, MIN_DRAFT_TABLE_PAGES), dtype=torch.int32),
        rope_cos_table=torch.ones((64, ROPE_HALF), dtype=torch.float32),
        rope_sin_table=torch.zeros((64, ROPE_HALF), dtype=torch.float32),
        draft_ids=torch.tensor([[101, 102, 103, 104, 105]], dtype=torch.int32),
        proposal_probs=proposal_probs,
        sidecar_fail0=make_sidecar(0, 1),
        sidecar_fail1=make_sidecar(1, 0),
        sidecar_ok=make_sidecar(1, 1),
        tokens_fail0=tokens_init.clone(),
        meta_fail0=make_meta(0),
        tokens_fail1=tokens_init.clone(),
        meta_fail1=make_meta(1),
        tokens_bad_gen=tokens_init.clone(),
        meta_bad_gen=make_meta(1),
        tokens_invalid=tokens_init.clone(),
        meta_invalid=make_meta(1, valid=0),
        tokens_ok=tokens_init.clone(),
        meta_ok=make_meta(1),
        meta_stoch_fail0=make_meta(0),
        meta_stoch_fail1=make_meta(0),
        meta_stoch_ok=make_meta(0),
    )


def golden_prefetch_gate(tensors):
    import torch

    tensors["accepted_counts_out"].zero_()
    tensors["committed_out"].zero_()
    # Only case 4 (both banks ready, live slot, and matching generation) commits recurrent state.
    tensors["accepted_counts_out"][4, 0] = 2
    tensors["committed_out"][4, 0] = 1
    tensors["tokens_ok"][0, 0] = 43
    tensors["tokens_ok"][0, 1:] = tensors["draft_ids"][0].to(tensors["tokens_ok"].dtype)
    meta = tensors["meta_ok"]
    meta[0, STATE_ANCHOR] = 9
    meta[0, STATE_COMMITTED] = 9
    meta[0, STATE_DRAFT_COUNT] = DSPARK_QUERY_WIDTH
    meta[0, STATE_PROPOSAL_FORMAT] = 0
    meta[0, STATE_PROPOSAL_START:] = 0
    for step, token in enumerate(tensors["draft_ids"][0].tolist()):
        meta[0, STATE_PROPOSAL_START + step * VOCAB + token] = 1065353216
    # Stochastic proposal storage writes only when both Engram banks succeed.
    tensors["meta_stoch_ok"][:, STATE_PROPOSAL_START:] = tensors["proposal_probs"].view(torch.int32)


if __name__ == "__main__":
    import argparse

    from golden import run

    from .validation import operator_specs

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    result = run(
        fn=prefetch_gate_test,
        specs=operator_specs(prefetch_gate_test, _prefetch_gate_inputs()),
        golden_fn=golden_prefetch_gate,
        config=dict(backend_type="a5", execution_mode=False, device_id=args.device),
        rtol=0, atol=0,
        compile_only=args.compile_only, runtime_dir=args.runtime_dir,
        a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
