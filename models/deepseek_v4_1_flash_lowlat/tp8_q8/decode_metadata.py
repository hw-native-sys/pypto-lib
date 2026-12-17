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
import pypto.language.distributed as pld

from ..config import (
    BLOCK_SIZE,
    C2A_STORAGE_ROWS,
    DECODE_BATCH,
    DSPARK_DRAFT_LAYERS,
    DSPARK_QUERY_WIDTH,
    MIN_DRAFT_TABLE_PAGES,
    MIN_WINDOW_TABLE_PAGES,
    TABLE_DYN,
    VOCAB_PER_TP,
)
from ..decode_metadata import (
    ACCEPT_ROW_WORK,
    C1A_TABLE_DYN,
    C2A_TABLE_DYN,
    HC_MULT,
    MAIN_IN,
    PADDED_ROWS,
    PREPARE_STARTS,
    QUERY_ROWS,
    REJECTION_STATE_META_WIDTH,
    ROPE_HALF,
    ROPE_ROWS_DYN,
    ROWS,
    STATE_ANCHOR,
    STATE_COMMITTED,
    STATE_DRAFT_COUNT,
    STATE_GENERATION,
    STATE_LIMIT,
    STATE_TOKEN_WIDTH,
    STATE_VALID,
    TARGET_ROWS,
    WINDOW,
    WINDOW_TABLE_DYN,
    D,
)
from ..lm_head import SAMPLED_IDS_PAD
from .tp_embedding import tp_embedding

STATE_META_WIDTH = 9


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
    for _core in pl.spmd(PADDED_ROWS, name_hint="decode_prepare"):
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
                        c2a_slot = pl.cast(
                            physical * C2A_STORAGE_ROWS + compressed % C2A_STORAGE_ROWS, pl.INT64
                        )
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
            window_indices[row : row + 1, :] = indices
    tp_embedding(padded_ids, embedding_weight, x_hc, pre_mix, mesh_window, mesh_signal, rank, 1, TARGET_ROWS)
    return x_hc, pre_mix, active_widths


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
    for _core in pl.spmd(DECODE_BATCH, name_hint="accept_state"):
        if _core == 0:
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
                    meta_row = pl.load(state_meta, [slot, 0], [1, 16], [1, STATE_META_WIDTH])
                    valid = pl.read(meta_row, [0, STATE_VALID])
                    generation = pl.read(meta_row, [0, STATE_GENERATION])
                    expected = pl.read(generations, [request])
                    if valid == 1 and generation == expected:
                        anchor = pl.read(meta_row, [0, STATE_ANCHOR])
                        limit = pl.read(meta_row, [0, STATE_LIMIT])
                        count = pl.read(meta_row, [0, STATE_DRAFT_COUNT])
                        count = pl.max(pl.min(count, width - 1), 0)
                        matched = pl.cast(0, pl.INT32)
                        still_matching = pl.cast(1, pl.INT32)
                        for offset in pl.range(DSPARK_QUERY_WIDTH):
                            if offset < count and still_matching == 1:
                                decision = pl.read(sampled_ids, [request * ROWS + offset, 1])
                                if decision == 1:
                                    matched = pl.cast(offset + 1, pl.INT32)
                                else:
                                    still_matching = pl.cast(0, pl.INT32)
                        accepted = pl.cast(matched + 1, pl.INT32)
                        next_token = pl.cast(pl.read(sampled_ids, [request * ROWS + matched, 0]), pl.INT64)
                        before = pl.load(state_tokens, [slot, 0], [1, 8])
                        last = pl.tile.create([1, 8], pl.INT32)
                        for back in pl.unroll(3):
                            index = matched - back
                            token_before = pl.cast(0, pl.INT32)
                            if index >= 0:
                                token_before = pl.cast(pl.tile.read(before, [0, index]), pl.INT32)
                            else:
                                token_before = pl.tile.read(meta_row, [0, 5 - index])
                            pl.tile.write(last, [0, back], token_before)
                        pl.store(pl.set_validshape(last, 1, 3), [slot, 6], state_meta)
                        element_state_tokens = pl.tile.create([1, 4], pl.INT64)
                        pl.tile.write(element_state_tokens, [0, 0], next_token)
                        pl.store(pl.set_validshape(element_state_tokens, 1, 1), [slot, 0], state_tokens)
                        element_state_meta = pl.tile.create([1, 8], pl.INT32)
                        pl.tile.write(element_state_meta, [0, 0], pl.cast(anchor + accepted, pl.INT32))
                        pl.store(
                            pl.set_validshape(element_state_meta, 1, 1), [slot, STATE_ANCHOR], state_meta
                        )
                        committed = pl.read(meta_row, [0, STATE_COMMITTED])
                        element_state_meta = pl.tile.create([1, 8], pl.INT32)
                        pl.tile.write(element_state_meta, [0, 0], pl.cast(committed + accepted, pl.INT32))
                        pl.store(
                            pl.set_validshape(element_state_meta, 1, 1), [slot, STATE_COMMITTED], state_meta
                        )
                        element_state_meta = pl.tile.create([1, 8], pl.INT32)
                        pl.tile.write(element_state_meta, [0, 0], pl.cast(0, pl.INT32))
                        pl.store(
                            pl.set_validshape(element_state_meta, 1, 1), [slot, STATE_DRAFT_COUNT], state_meta
                        )
                        if anchor + accepted + DSPARK_QUERY_WIDTH < limit:
                            can_draft = pl.cast(1, pl.INT32)
                pl.write(accepted_counts, [request], accepted)
                pl.write(num_sampled, [request], pl.cast(accepted * can_draft, pl.INT32))
                pl.write(last_sampled, [request], next_token)
                pl.write(anchor_ids, [request], next_token)
                first = pl.cast((anchor + accepted) * can_draft, pl.INT32)
                pl.write(first_query_positions, [request], first)
                pl.write(original_anchors, [request], anchor)
    for core in pl.spmd(64, name_hint="accept_rows"):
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
                    cos = rope_cos_table[position : position + 1, :]
                    sin = rope_sin_table[position : position + 1, :]
                context_rope_cos[work : work + 1, :] = cos
                context_rope_sin[work : work + 1, :] = sin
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
                    cos = rope_cos_table[position : position + 1, :]
                    sin = rope_sin_table[position : position + 1, :]
                query_rope_cos[row : row + 1, :] = cos
                query_rope_sin[row : row + 1, :] = sin
    return target_hidden_padded[:TARGET_ROWS, :]
