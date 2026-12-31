# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare, publish, accept, and commit V4.1 DSpark decode state."""

import pypto.language as pl

from .config import (
    BLOCK_SIZE,
    C2A_STORAGE_ROWS,
    DECODE_BATCH,
    DECODE_SEQ,
    DSPARK_DRAFT_LAYERS,
    DSPARK_QUERY_WIDTH,
    REPLAY_DRAFTS,
    MIN_DRAFT_TABLE_PAGES,
    MIN_WINDOW_TABLE_PAGES,
    FLASH,
    TABLE_DYN,
)
from .engram import N_HASH_COLS, engram_hash_row
from .sample import SAMPLED_IDS_PAD, VOCAB

# Dynamic shape variables.
ROPE_ROWS_DYN = pl.dynamic("DECODE_DSPARK_ROPE_ROWS_DYN")
WINDOW_TABLE_DYN = pl.dynamic("DSPARK_WINDOW_TABLE_DYN")
C2A_TABLE_DYN = pl.dynamic("DECODE_C2A_TABLE_DYN")
C1A_TABLE_DYN = pl.dynamic("DECODE_C1A_TABLE_DYN")

# model config
ROWS = DECODE_SEQ
EOS_TOKEN_ID = FLASH.eos_token_id
STATE_VALID = 0
STATE_GENERATION = 1
STATE_ANCHOR = 2
STATE_COMMITTED = 3
STATE_DRAFT_COUNT = 4
STATE_LIMIT = 5
STATE_PROPOSAL_FORMAT = 6
STATE_ENGRAM_HISTORY_START = 7
STATE_ENGRAM_HISTORY_WIDTH = FLASH.engram_max_ngram_size - 1
STATE_META_WIDTH = STATE_ENGRAM_HISTORY_START + STATE_ENGRAM_HISTORY_WIDTH
PROPOSAL_POINT_MASS = 0x44535001
STATE_PROPOSAL_START = 16
REJECTION_STATE_META_WIDTH = STATE_PROPOSAL_START + DSPARK_QUERY_WIDTH * VOCAB
PROPOSAL_COPY_TILE = 1280
STATE_TOKEN_WIDTH = ROWS
STATE_TOKEN_TILE = (STATE_TOKEN_WIDTH + 3) // 4 * 4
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
ACCEPT_WORKERS = min(64, ACCEPT_ROW_WORK)


@pl.jit.inline(auto_scope=False)
def decode_prepare(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    state_tokens: pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64],
    state_meta: pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32],
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    window_table: pl.Tensor[[DECODE_BATCH, WINDOW_TABLE_DYN], pl.INT32],
    c2a_table: pl.Tensor[[DECODE_BATCH, C2A_TABLE_DYN], pl.INT32],
    c1a_table: pl.Tensor[[DECODE_BATCH, C1A_TABLE_DYN], pl.INT32],
    position_ids: pl.Tensor[[PADDED_ROWS], pl.INT32],
    request_ids: pl.Tensor[[PADDED_ROWS], pl.INT32],
    window_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    window_indices: pl.Tensor[[PADDED_ROWS, WINDOW], pl.INT32],
    c2a_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    c1a_slots: pl.Tensor[[PADDED_ROWS], pl.INT64],
    query_starts: pl.Tensor[[DECODE_BATCH + 1], pl.INT32],
    logit_row_indices: pl.Tensor[[PADDED_ROWS], pl.INT32],
    token_map: pl.Tensor, multipliers: pl.Tensor, primes: pl.Tensor, offsets: pl.Tensor,
):
    """Prepare both Engram banks and the target-row metadata in one dispatch."""
    window_table.bind_dynamic(1, WINDOW_TABLE_DYN)
    c2a_table.bind_dynamic(1, C2A_TABLE_DYN)
    c1a_table.bind_dynamic(1, C1A_TABLE_DYN)
    padded_ids = pl.create_tensor([PADDED_ROWS], dtype=pl.INT64)
    hashes = pl.create_tensor([2 * PADDED_ROWS, N_HASH_COLS], dtype=pl.INT32)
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
    workers = pl.min(2 * PADDED_ROWS, pl.system.available_aiv_count())
    for _core in pl.spmd(workers, name_hint="decode_prepare_engram"):
        for request in pl.range(_core, DECODE_BATCH + 1, workers):
            element_query_starts = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(element_query_starts, [0, 0], pl.cast(request * ROWS, pl.INT32))
            pl.store(pl.set_validshape(element_query_starts, 1, 1), [0, request], flat_query_starts)
        for work in pl.range(_core, 2 * PADDED_ROWS, workers):
            row = work % PADDED_ROWS
            layer = work // PADDED_ROWS
            slot = pl.cast(-1, pl.INT32)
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
                if layer == 0 and offset == 0:
                    element_active_widths = pl.tile.create([1, 8], pl.INT32)
                    pl.tile.write(element_active_widths, [0, 0], width)
                    pl.store(pl.set_validshape(element_active_widths, 1, 1), [0, request], flat_active_widths)
                if offset < width:
                    token = pl.read(state_tokens, [slot, offset])
                    position = pl.cast(anchor + offset, pl.INT32)
                    mapped_request = pl.cast(request, pl.INT32)
            engram_hash_row(state_tokens, state_meta, token_map, multipliers, primes, offsets,
                            hashes, layer, row, slot, mapped_request >= 0, STATE_ENGRAM_HISTORY_START)
            if layer == 0:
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
    engram_ids = pl.reshape(hashes, [2 * PADDED_ROWS * N_HASH_COLS, 1])
    return active_widths, padded_ids, engram_ids


@pl.jit.inline(auto_scope=False)
def _accept_prefix(
    sampled_ids: pl.Tensor, request: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INT32],
    latency_replay: pl.constexpr,
):
    """Keep the first rejection, bonus or verified EOS as the next pending anchor."""
    if latency_replay:
        matched = pl.cast(pl.min(count, REPLAY_DRAFTS), pl.INT32)
    else:
        matched = pl.cast(0, pl.INT32)
        for offset in pl.range(DSPARK_QUERY_WIDTH):
            if offset < count and offset == matched:
                row = request * ROWS + offset
                decision = pl.read(sampled_ids, [row, 1])
                token = pl.read(sampled_ids, [row, 0])
                if decision == 1 and token != EOS_TOKEN_ID:
                    matched = pl.cast(offset + 1, pl.INT32)
    boundary = pl.read(sampled_ids, [request * ROWS + matched, 0])
    return matched, boundary


@pl.jit.inline(auto_scope=False)
def _commit_prefix(
    sampled_ids: pl.Tensor, state_tokens: pl.Tensor, state_meta: pl.Tensor,
    request: pl.Scalar[pl.INDEX], slot: pl.Scalar[pl.INT32], width: pl.Scalar[pl.INT32],
    expected: pl.Scalar[pl.INT32], latency_replay: pl.constexpr,
):
    """Advance one slot through the accepted prefix, leaving its final token pending."""
    accepted = pl.cast(0, pl.INT32)
    anchor = pl.cast(0, pl.INT32)
    can_draft = pl.cast(0, pl.INT32)
    next_token = pl.cast(0, pl.INT64)
    if slot >= 0 and slot < DECODE_BATCH and width > 0 and width <= ROWS:
        header = pl.load(state_meta, [slot, 0], [1, STATE_PROPOSAL_START])
        valid = pl.tile.read(header, [0, STATE_VALID])
        generation = pl.tile.read(header, [0, STATE_GENERATION])
        if valid == 1 and generation == expected:
            anchor = pl.cast(pl.tile.read(header, [0, STATE_ANCHOR]), pl.INT32)
            limit = pl.tile.read(header, [0, STATE_LIMIT])
            count = pl.tile.read(header, [0, STATE_DRAFT_COUNT])
            count = pl.max(pl.min(count, width - 1), 0)
            matched, boundary = _accept_prefix(sampled_ids, request, count, latency_replay)
            accepted = pl.cast(matched + 1, pl.INT32)
            next_token = pl.cast(boundary, pl.INT64)

            # Shift newest-first history backwards before replacing the old anchor.
            # Keep the K5 row's six live int64 values in a 32-byte-aligned tile.
            tokens = pl.load(state_tokens, [slot, 0], [1, STATE_TOKEN_TILE], valid_shape=[1, STATE_TOKEN_WIDTH])
            for reverse in pl.unroll(STATE_ENGRAM_HISTORY_WIDTH):
                h = STATE_ENGRAM_HISTORY_WIDTH - 1 - reverse
                if matched >= h:
                    token = pl.cast(pl.tile.read(tokens, [0, matched - h]), pl.INT32)
                else:
                    token = pl.tile.read(header, [0, STATE_ENGRAM_HISTORY_START + h - matched - 1])
                pl.tile.write(header, [0, STATE_ENGRAM_HISTORY_START + h], token)
            pl.tile.write(tokens, [0, 0], next_token)
            pl.store(tokens, [slot, 0], state_tokens)

            # Publish the counters and validity in one header store. Both Markov
            # publishers require a live slot before installing the next proposals.
            committed = pl.tile.read(header, [0, STATE_COMMITTED])
            pl.tile.write(header, [0, STATE_ANCHOR], pl.cast(anchor + accepted, pl.INT32))
            pl.tile.write(header, [0, STATE_COMMITTED], pl.cast(committed + accepted, pl.INT32))
            pl.tile.write(header, [0, STATE_DRAFT_COUNT], pl.cast(0, pl.INT32))
            if not latency_replay and boundary == EOS_TOKEN_ID:
                pl.tile.write(header, [0, STATE_VALID], pl.cast(0, pl.INT32))
            elif anchor + accepted + DSPARK_QUERY_WIDTH < limit:
                can_draft = pl.cast(1, pl.INT32)
            pl.store(header, [slot, 0], state_meta)
    return accepted, anchor, can_draft, next_token


@pl.jit.inline(auto_scope=False)
def _accepted_token(
    sampled_ids: pl.Tensor, state_tokens: pl.Tensor, slot_ids: pl.Tensor,
    request: pl.Scalar[pl.INDEX], offset: pl.Scalar[pl.INDEX], accepted: pl.Scalar[pl.INT32],
    latency_replay: pl.constexpr,
):
    """Read only accepted verification rows. Replay uses the saved prefix and target boundary."""
    token = pl.cast(-1, pl.INT32)
    if offset < accepted:
        token = pl.read(sampled_ids, [request * ROWS + offset, 0])
        if latency_replay:
            if offset < accepted - 1:
                slot = pl.read(slot_ids, [request])
                token = pl.cast(pl.read(state_tokens, [slot, offset + 1]), pl.INT32)
    return token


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
    latency_replay: pl.constexpr = False,
):
    """Accept proposals by state-slot owner, then publish context and query rows in parallel."""
    block_tables.bind_dynamic(2, TABLE_DYN)
    rope_cos_table.bind_dynamic(0, ROPE_ROWS_DYN)
    rope_sin_table.bind_dynamic(0, ROPE_ROWS_DYN)
    original_anchors = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    table_blocks = pl.tensor.dim(block_tables, 2)
    rope_rows = pl.tensor.dim(rope_cos_table, 0)
    markov_capacity = pl.tensor.dim(markov_row_indices, 0)
    for _core in pl.spmd(DECODE_BATCH, name_hint='accept_state'):
        if _core == 0:
            # Markov consumes the live query rows followed by -1 padding.
            for column in pl.range(markov_capacity):
                value = pl.cast(-1, pl.INT32)
                if column < QUERY_ROWS:
                    value = pl.cast(column, pl.INT32)
                pl.write(markov_row_indices, [column], value)
        for request in pl.range(DECODE_BATCH):
            owner = pl.cast(request, pl.INT32)
            owned_slot = pl.read(slot_ids, [request])
            if owned_slot >= 0 and owned_slot < DECODE_BATCH:
                owner = owned_slot
            if owner % DECODE_BATCH == _core:
                width = pl.read(active_widths, [request])
                expected = pl.read(generations, [request])
                accepted, anchor, can_draft, next_token = _commit_prefix(
                    sampled_ids, state_tokens, state_meta, request, owned_slot, width, expected, latency_replay,
                )
                pl.write(accepted_counts, [request], accepted)
                pl.write(num_sampled, [request], pl.cast(accepted * can_draft, pl.INT32))
                pl.write(last_sampled, [request], next_token)
                pl.write(anchor_ids, [request], next_token)
                first = pl.cast((anchor + accepted) * can_draft, pl.INT32)
                pl.write(first_query_positions, [request], first)
                pl.write(original_anchors, [request], anchor)
    for core in pl.spmd(ACCEPT_WORKERS, name_hint='accept_rows'):
        for work in pl.range(core, ACCEPT_ROW_WORK, ACCEPT_WORKERS):
            if work < TARGET_ROWS:
                request = work // ROWS
                offset = work % ROWS
                accepted = pl.read(accepted_counts, [request])
                sampled = pl.read(num_sampled, [request])
                anchor = pl.read(original_anchors, [request])
                token = _accepted_token(sampled_ids, state_tokens, slot_ids, request, offset, accepted, latency_replay)
                position = pl.cast(0, pl.INT32)
                if offset < accepted:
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
def _store_proposal_probs_body(
    slot_ids: pl.Tensor,
    generations: pl.Tensor,
    state_meta: pl.Tensor,
    proposal_probs: pl.Tensor,
    worker: pl.Scalar[pl.INDEX],
    tiles: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX],
):
    for request in pl.range(DECODE_BATCH):
        slot = pl.read(slot_ids, [request])
        if slot >= 0 and slot < DECODE_BATCH:
            generation = pl.read(state_meta, [slot, STATE_GENERATION])
            expected = pl.read(generations, [request])
            valid = pl.read(state_meta, [slot, STATE_VALID])
            count = pl.read(state_meta, [slot, STATE_DRAFT_COUNT])
            anchor = pl.read(state_meta, [slot, STATE_ANCHOR])
            limit = pl.read(state_meta, [slot, STATE_LIMIT])
            if valid == 1 and generation == expected and count == 0 and anchor + DSPARK_QUERY_WIDTH < limit:
                for tile in pl.range(worker, tiles, workers):
                    start = tile * PROPOSAL_COPY_TILE
                    probs = proposal_probs[request : request + 1, start : start + PROPOSAL_COPY_TILE]
                    words = pl.reinterpret_view(probs, pl.INT32)
                    dest = STATE_PROPOSAL_START + start
                    state_meta[slot : slot + 1, dest : dest + PROPOSAL_COPY_TILE] = words
    return state_meta


@pl.jit.inline
def store_proposal_probs(
    slot_ids: pl.Tensor,
    generations: pl.Tensor,
    state_meta: pl.Tensor,
    proposal_probs: pl.Tensor,
):
    tiles = DSPARK_QUERY_WIDTH * VOCAB // PROPOSAL_COPY_TILE
    workers = pl.min(tiles, pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="dspark_store_proposal_probs"):
        _store_proposal_probs_body(slot_ids, generations, state_meta, proposal_probs, worker, tiles, workers)
    return state_meta


@pl.jit.inline
def store_greedy_proposal_probs(
    slot_ids: pl.Tensor, generations: pl.Tensor, state_meta: pl.Tensor, draft_ids: pl.Tensor,
):
    # The dense ABI writes each final tile directly to recurrent state.
    tiles_per_step = VOCAB // PROPOSAL_COPY_TILE
    tiles = DSPARK_QUERY_WIDTH * tiles_per_step
    workers = pl.min(tiles, pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="dspark_store_greedy_probs"):
        for request in pl.range(DECODE_BATCH):
            slot = pl.read(slot_ids, [request])
            if slot >= 0 and slot < DECODE_BATCH:
                valid = pl.read(state_meta, [slot, STATE_VALID])
                generation = pl.read(state_meta, [slot, STATE_GENERATION])
                expected = pl.read(generations, [request])
                count = pl.read(state_meta, [slot, STATE_DRAFT_COUNT])
                anchor = pl.read(state_meta, [slot, STATE_ANCHOR])
                limit = pl.read(state_meta, [slot, STATE_LIMIT])
                if valid == 1 and generation == expected and count == 0 and anchor + DSPARK_QUERY_WIDTH < limit:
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


@pl.jit.inline
def _commit_drafts_body(
    slot_ids: pl.Tensor,
    generations: pl.Tensor,
    draft_ids: pl.Tensor,
    state_tokens: pl.Tensor,
    state_meta: pl.Tensor,
    committed: pl.Tensor,
    compact: pl.Scalar[pl.BOOL],
):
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
            if valid == 1 and generation == expected and count == 0:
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
def commit_drafts(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    draft_ids: pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32],
    state_tokens: pl.InOut[pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    committed: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    compact: pl.Scalar[pl.BOOL],
):
    for _core in pl.spmd(1, name_hint="dspark_commit_drafts"):
        _commit_drafts_body(slot_ids, generations, draft_ids, state_tokens, state_meta, committed, compact)
    return state_tokens, state_meta, committed
