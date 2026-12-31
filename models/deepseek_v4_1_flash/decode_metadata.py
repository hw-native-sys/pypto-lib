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

from config import BLOCK_SIZE, C2A_STORAGE_ROWS, DECODE_BATCH, DECODE_SEQ
from config import DSPARK_QUERY_WIDTH, DSPARK_DRAFT_LAYERS, FLASH, TABLE_DYN
from lm_head import SAMPLED_IDS_PAD
from input_pack import VOCAB_DYN, pack_x_hc


# Dynamic shape variables.
ROPE_ROWS_DYN = pl.dynamic("DECODE_DSPARK_ROPE_ROWS_DYN")
WINDOW_TABLE_DYN = pl.dynamic("DSPARK_WINDOW_TABLE_DYN")
C2A_TABLE_DYN = pl.dynamic("DECODE_C2A_TABLE_DYN")
C1A_TABLE_DYN = pl.dynamic("DECODE_C1A_TABLE_DYN")
STATE_SLOTS_DYN = pl.dynamic("DSPARK_STATE_SLOTS_DYN")

# model config
STATE_VALID = 0
STATE_GENERATION = 1
STATE_ANCHOR = 2
STATE_COMMITTED = 3
STATE_DRAFT_COUNT = 4
STATE_LIMIT = 5
STATE_ENGRAM_HISTORY_START = 6
STATE_ENGRAM_HISTORY_WIDTH = 3
STATE_META_WIDTH = STATE_ENGRAM_HISTORY_START + STATE_ENGRAM_HISTORY_WIDTH
REJECTION_STATE_META_WIDTH = 16
STATE_TOKEN_WIDTH = DECODE_SEQ
ROPE_HALF = FLASH.qk_rope_head_dim // 2
MAX_TOKEN = DECODE_BATCH * DECODE_SEQ
DRAFT_TOKEN = DECODE_BATCH * DSPARK_QUERY_WIDTH
D = FLASH.hidden_size
HC_MULT = FLASH.hc_mult
WINDOW = FLASH.sliding_window
MAIN_IN = DSPARK_DRAFT_LAYERS * D

# tiling
MAX_TOKEN_PADDED = (MAX_TOKEN + 15) // 16 * 16
PACK_X_HC_TILE = D if MAX_TOKEN_PADDED >= 64 else D // 2 if MAX_TOKEN_PADDED >= 32 else D // 4
PREPARE_STARTS = DECODE_BATCH + 1
REQUEST_TILE = (DECODE_BATCH + 7) // 8 * 8
INIT_MASK_TILE = 64
PUBLISH_META_TILE = 8


@pl.jit.inline(auto_scope=False)
def apply_dspark_slot_inits(
    init_slot_mask: pl.Tensor[[STATE_SLOTS_DYN], pl.INT32],
    init_state_tokens: pl.Tensor[[STATE_SLOTS_DYN, STATE_TOKEN_WIDTH], pl.INT64],
    init_state_meta: pl.Tensor[[STATE_SLOTS_DYN, REJECTION_STATE_META_WIDTH], pl.INT32],
    state_tokens: pl.InOut[pl.Tensor[[STATE_SLOTS_DYN, STATE_TOKEN_WIDTH], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[STATE_SLOTS_DYN, REJECTION_STATE_META_WIDTH], pl.INT32]],
):
    """Apply per-step staged DSpark slot headers into resident decode state."""
    init_slot_mask.bind_dynamic(0, STATE_SLOTS_DYN)
    init_state_tokens.bind_dynamic(0, STATE_SLOTS_DYN)
    init_state_meta.bind_dynamic(0, STATE_SLOTS_DYN)
    state_tokens.bind_dynamic(0, STATE_SLOTS_DYN)
    state_meta.bind_dynamic(0, STATE_SLOTS_DYN)
    state_slots = pl.tensor.dim(state_tokens, 0)
    flat_init_mask = pl.reshape(init_slot_mask, [1, state_slots])
    for _core in pl.spmd(1, name_hint="apply_dspark_slot_inits"):
        for base in pl.range(0, state_slots, INIT_MASK_TILE):
            chunk = pl.min(INIT_MASK_TILE, state_slots - base)
            mask_tile = pl.load(flat_init_mask, [0, base], [1, INIT_MASK_TILE], [1, chunk])
            for offset in pl.range(chunk):
                if pl.tile.read(mask_tile, [0, offset]) != 0:
                    slot = base + offset
                    tokens_tile = pl.load(init_state_tokens, [slot, 0], [1, 8], [1, STATE_TOKEN_WIDTH])
                    pl.store(
                        pl.set_validshape(tokens_tile, 1, STATE_TOKEN_WIDTH),
                        [slot, 0],
                        state_tokens,
                    )
                    meta_tile = pl.load(init_state_meta, [slot, 0], [1, 16], [1, STATE_META_WIDTH])
                    # Compact MTP pool rows are batch-row-indexed per step; clear any staged draft count.
                    pl.tile.write(meta_tile, [0, STATE_DRAFT_COUNT], pl.cast(0, pl.INT32))
                    pl.store(
                        pl.set_validshape(meta_tile, 1, STATE_META_WIDTH),
                        [slot, 0],
                        state_meta,
                    )


@pl.jit.inline(auto_scope=False)
def decode_prepare(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    state_tokens: pl.InOut[pl.Tensor[[STATE_SLOTS_DYN, STATE_TOKEN_WIDTH], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[STATE_SLOTS_DYN, REJECTION_STATE_META_WIDTH], pl.INT32]],
    draft_ids: pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32],
    proposal_owner: pl.Tensor[[DECODE_BATCH], pl.INT32],
    committed: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    window_table: pl.Tensor[[DECODE_BATCH, WINDOW_TABLE_DYN], pl.INT32],
    c2a_table: pl.Tensor[[DECODE_BATCH, C2A_TABLE_DYN], pl.INT32],
    c1a_table: pl.Tensor[[DECODE_BATCH, C1A_TABLE_DYN], pl.INT32],
    x_hc: pl.Tensor[[MAX_TOKEN_PADDED, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[MAX_TOKEN_PADDED, HC_MULT], pl.FP32],
    position_ids: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT32],
    request_ids: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT32],
    window_slots: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT32],
    window_indices: pl.Tensor[[MAX_TOKEN_PADDED, WINDOW], pl.INT32],
    c2a_slots: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT64],
    c1a_slots: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT64],
    query_starts: pl.Tensor[[DECODE_BATCH + 1], pl.INT32],
    logit_row_indices: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT32],
    proposals: pl.Out[pl.Tensor[[MAX_TOKEN, SAMPLED_IDS_PAD], pl.INT32]],
    sampling_positions: pl.Out[pl.Tensor[[MAX_TOKEN], pl.INT32]],
    local_batch: pl.Scalar[pl.INDEX],
    attn_tokens: pl.Scalar[pl.INDEX],
):
    """Publish the draft block and prepare its target verification rows."""
    embedding_weight.bind_dynamic(0, VOCAB_DYN)
    state_tokens.bind_dynamic(0, STATE_SLOTS_DYN)
    state_meta.bind_dynamic(0, STATE_SLOTS_DYN)
    window_table.bind_dynamic(1, WINDOW_TABLE_DYN)
    c2a_table.bind_dynamic(1, C2A_TABLE_DYN)
    c1a_table.bind_dynamic(1, C1A_TABLE_DYN)
    padded_ids = pl.create_tensor([MAX_TOKEN_PADDED], dtype=pl.INT64)
    state_slots = pl.tensor.dim(state_tokens, 0)
    table_pages = pl.tensor.dim(window_table, 1)
    c2a_pages = pl.tensor.dim(c2a_table, 1)
    c1a_pages = pl.tensor.dim(c1a_table, 1)
    flat_query_starts = pl.reshape(query_starts, [1, PREPARE_STARTS])
    flat_active_widths = pl.reshape(active_widths, [1, DECODE_BATCH])
    flat_proposal_owner = pl.reshape(proposal_owner, [1, DECODE_BATCH])
    flat_committed = pl.reshape(committed, [1, DECODE_BATCH])
    flat_logit_row_indices = pl.reshape(logit_row_indices, [1, MAX_TOKEN_PADDED])
    flat_padded_ids = pl.reshape(padded_ids, [1, MAX_TOKEN_PADDED])
    flat_position_ids = pl.reshape(position_ids, [1, MAX_TOKEN_PADDED])
    flat_sampling_positions = pl.reshape(sampling_positions, [1, MAX_TOKEN])
    flat_request_ids = pl.reshape(request_ids, [1, MAX_TOKEN_PADDED])
    flat_window_slots = pl.reshape(window_slots, [1, MAX_TOKEN_PADDED])
    flat_c2a_slots = pl.reshape(c2a_slots, [1, MAX_TOKEN_PADDED])
    flat_c1a_slots = pl.reshape(c1a_slots, [1, MAX_TOKEN_PADDED])
    workers = pl.min(MAX_TOKEN_PADDED, pl.system.available_aiv_count())
    for _core in pl.spmd(workers, name_hint='decode_prepare'):
        stride = pl.tile.get_block_num()
        owners = pl.load(flat_proposal_owner, [0, 0], [1, REQUEST_TILE], [1, DECODE_BATCH])
        for request in pl.range(_core, DECODE_BATCH + 1, stride):
            element_query_starts = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(element_query_starts, [0, 0], pl.cast(request * DECODE_SEQ, pl.INT32))
            pl.store(pl.set_validshape(element_query_starts, 1, 1), [0, request], flat_query_starts)
        for row in pl.range(_core, MAX_TOKEN_PADDED, stride):
            request = row // DECODE_SEQ
            offset = row % DECODE_SEQ
            active = row < MAX_TOKEN
            token = pl.cast(0, pl.INT64)
            position = pl.cast(-1, pl.INT32)
            mapped_request = pl.cast(-1, pl.INT32)
            if active:
                width = pl.cast(0, pl.INT32)
                published = pl.cast(0, pl.INT32)
                slot = pl.read(slot_ids, [request])
                if request < local_batch and slot >= 0 and slot < state_slots:
                    header = pl.load(state_meta, [slot, 0], [1, 16], [1, STATE_META_WIDTH])
                    valid = pl.tile.read(header, [0, STATE_VALID])
                    generation = pl.tile.read(header, [0, STATE_GENERATION])
                    expected = pl.read(generations, [request])
                    anchor = pl.tile.read(header, [0, STATE_ANCHOR])
                    limit = pl.tile.read(header, [0, STATE_LIMIT])
                    if valid == 1 and generation == expected and anchor < limit:
                        owner = pl.tile.read(owners, [0, request])
                        count = pl.cast(0, pl.INT32)
                        if owner >= 0:
                            count = pl.cast(DSPARK_QUERY_WIDTH, pl.INT32)
                        width = pl.cast(1, pl.INT32)
                        if anchor + count < limit:
                            width = pl.cast(count + 1, pl.INT32)
                        remaining_rows = pl.cast(attn_tokens - request * DECODE_SEQ, pl.INT32)
                        width = pl.min(width, remaining_rows)
                        if offset < width:
                            if offset > 0 and owner >= 0:
                                # Read this round's proposals directly from Markov.
                                drafts = pl.load(draft_ids, [owner, 0], [1, 8], [1, DSPARK_QUERY_WIDTH])
                                token = pl.cast(pl.tile.read(drafts, [0, offset - 1]), pl.INT64)
                            else:
                                tokens = pl.load(state_tokens, [slot, 0], [1, 8], [1, STATE_TOKEN_WIDTH])
                                token = pl.tile.read(tokens, [0, offset])
                            position = pl.cast(anchor + offset, pl.INT32)
                            mapped_request = pl.cast(request, pl.INT32)
                            if offset > 0 and owner >= 0:
                                # The preceding logit row verifies this token against owner's compact pool block.
                                proposal_row = row - 1
                                pair = pl.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=-1)
                                pl.write(pair, [0, 0], pl.cast(token, pl.INT32))
                                pl.write(pair, [0, 1], pl.cast(owner, pl.INT32))
                                pool_row = (owner + 1) * DSPARK_QUERY_WIDTH + offset - 1
                                pl.write(pair, [0, 2], pl.cast(pool_row, pl.INT32))
                                proposals[proposal_row : proposal_row + 1, :] = pair
                        if offset == 0 and owner == request:
                            drafts = pl.load(draft_ids, [request, 0], [1, 8], [1, DSPARK_QUERY_WIDTH])
                            published_tokens = pl.tile.create([1, 8], pl.INT64)
                            for step in pl.unroll(DSPARK_QUERY_WIDTH):
                                draft = pl.cast(pl.tile.read(drafts, [0, step]), pl.INT64)
                                pl.tile.write(published_tokens, [0, step], draft)
                            pl.store(pl.set_validshape(published_tokens, 1, DSPARK_QUERY_WIDTH), [slot, 1], state_tokens)
                            draft_count = pl.tile.full([1, 8], pl.INT32, DSPARK_QUERY_WIDTH)
                            pl.store(pl.set_validshape(draft_count, 1, 1), [slot, STATE_DRAFT_COUNT], state_meta)
                            published = pl.cast(1, pl.INT32)
                if offset >= width - 1:
                    no_proposal = pl.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=-1)
                    proposals[row : row + 1, :] = no_proposal
                if offset == 0:
                    active_width = pl.tile.create([1, 8], pl.INT32)
                    pl.tile.write(active_width, [0, 0], width)
                    pl.store(pl.set_validshape(active_width, 1, 1), [0, request], flat_active_widths)
                    committed_value = pl.tile.create([1, 8], pl.INT32)
                    pl.tile.write(committed_value, [0, 0], published)
                    pl.store(pl.set_validshape(committed_value, 1, 1), [0, request], flat_committed)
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
            if active:
                sampling_pos = pl.cast(0, pl.INT32)
                if mapped_request >= 0 and position >= 0:
                    sampling_pos = pl.cast(position + 1, pl.INT32)
                element_sampling_pos = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(element_sampling_pos, [0, 0], sampling_pos)
                pl.store(pl.set_validshape(element_sampling_pos, 1, 1), [0, row], flat_sampling_positions)
            element_request_ids = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(element_request_ids, [0, 0], mapped_request)
            pl.store(pl.set_validshape(element_request_ids, 1, 1), [0, row], flat_request_ids)
            window_slot = pl.cast(-1, pl.INT32)
            c2a_slot = pl.cast(-1, pl.INT64)
            c1a_slot = pl.cast(-1, pl.INT64)
            if mapped_request >= 0 and position >= 0:
                page = position // BLOCK_SIZE
                if table_pages > 0:
                    physical = pl.read(window_table, [request, page % table_pages])
                    if physical >= 0:
                        window_slot = pl.cast(physical * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT32)
                if page < c1a_pages:
                    physical = pl.read(c1a_table, [request, page])
                    if physical >= 0:
                        c1a_slot = pl.cast(physical * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT64)
                compressed = position // 2
                if (position + 1) % 2 == 0 and compressed // C2A_STORAGE_ROWS < c2a_pages:
                    physical = pl.read(c2a_table, [request, compressed // C2A_STORAGE_ROWS])
                    if physical >= 0:
                        c2a_slot = pl.cast(physical * C2A_STORAGE_ROWS + compressed % C2A_STORAGE_ROWS, pl.INT64)
            element_window_slots = pl.tile.create([1, 8], pl.INT32)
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
                    if table_pages > 0:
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
        for row in pl.range(_core, MAX_TOKEN_PADDED, stride):
            for lane in pl.range(HC_MULT):
                value = pl.cast(0.0, pl.FP32)
                if lane == 0:
                    value = pl.cast(1.0, pl.FP32)
                element_pre_mix = pl.tile.create([1, 8], pl.FP32)
                pl.tile.write(element_pre_mix, [0, 0], value)
                pl.store(pl.set_validshape(element_pre_mix, 1, 1), [row, lane], pre_mix)
    pack_rows = pl.tensor.dim(padded_ids, 0)
    pack_x_hc(padded_ids, embedding_weight, x_hc, pack_rows, hidden_tile=PACK_X_HC_TILE)
    return x_hc, pre_mix, active_widths



@pl.jit.inline(auto_scope=False)
def decode_accept(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    sampled_ids: pl.Tensor[[MAX_TOKEN, SAMPLED_IDS_PAD], pl.INT32],
    state_tokens: pl.Tensor[[STATE_SLOTS_DYN, STATE_TOKEN_WIDTH], pl.INT64],
    state_meta: pl.Tensor[[STATE_SLOTS_DYN, REJECTION_STATE_META_WIDTH], pl.INT32],
    accepted_ids: pl.Tensor[[DECODE_BATCH, DECODE_SEQ], pl.INT32],
    accepted_counts: pl.Tensor[[DECODE_BATCH], pl.INT32],
    num_sampled: pl.Tensor[[DECODE_BATCH], pl.INT32],
    last_sampled: pl.Tensor[[DECODE_BATCH], pl.INT64],
    anchor_ids: pl.Tensor[[DECODE_BATCH], pl.INT64],
    first_query_positions: pl.Tensor[[DECODE_BATCH], pl.INT32],
    target_hidden_padded: pl.Tensor[[MAX_TOKEN_PADDED, MAIN_IN], pl.BF16],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH, TABLE_DYN], pl.INT32],
    rope_table: pl.Tensor[[ROPE_ROWS_DYN, 2 * ROPE_HALF], pl.FP32],
    context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, MAX_TOKEN], pl.INT64],
    context_rope_cos: pl.Tensor[[MAX_TOKEN, ROPE_HALF], pl.FP32],
    context_rope_sin: pl.Tensor[[MAX_TOKEN, ROPE_HALF], pl.FP32],
    query_rope_cos: pl.Tensor[[DRAFT_TOKEN, ROPE_HALF], pl.FP32],
    query_rope_sin: pl.Tensor[[DRAFT_TOKEN, ROPE_HALF], pl.FP32],
    forced_accept_counts: pl.Tensor,
    use_accept_control: pl.constexpr = False,
):
    """Accept proposals by slot owner and publish each request's context and query rows."""
    state_tokens.bind_dynamic(0, STATE_SLOTS_DYN)
    state_meta.bind_dynamic(0, STATE_SLOTS_DYN)
    block_tables.bind_dynamic(2, TABLE_DYN)
    rope_table.bind_dynamic(0, ROPE_ROWS_DYN)
    state_slots = pl.tensor.dim(state_tokens, 0)
    flat_slot_ids = pl.reshape(slot_ids, [1, DECODE_BATCH])
    flat_generations = pl.reshape(generations, [1, DECODE_BATCH])
    flat_widths = pl.reshape(active_widths, [1, DECODE_BATCH])
    table_blocks = pl.tensor.dim(block_tables, 2)
    rope_rows = pl.tensor.dim(rope_table, 0)
    flat_accepted_counts = pl.reshape(accepted_counts, [1, DECODE_BATCH])
    flat_num_sampled = pl.reshape(num_sampled, [1, DECODE_BATCH])
    flat_last_sampled = pl.reshape(last_sampled, [1, DECODE_BATCH])
    flat_anchor_ids = pl.reshape(anchor_ids, [1, DECODE_BATCH])
    flat_first_query_positions = pl.reshape(first_query_positions, [1, DECODE_BATCH])
    workers = pl.min(DECODE_BATCH, pl.system.available_aiv_count())
    for _core in pl.spmd(workers, name_hint='decode_accept'):
        stride = pl.tile.get_block_num()
        cached_slots = pl.load(flat_slot_ids, [0, 0], [1, REQUEST_TILE], [1, DECODE_BATCH])
        cached_generations = pl.load(flat_generations, [0, 0], [1, REQUEST_TILE], [1, DECODE_BATCH])
        cached_widths = pl.load(flat_widths, [0, 0], [1, REQUEST_TILE], [1, DECODE_BATCH])
        for request in pl.range(DECODE_BATCH):
            owner = pl.cast(request, pl.INT32)
            owned_slot = pl.cast(0, pl.INT32)
            owned_slot = pl.read(cached_slots, [0, request])
            if owned_slot >= 0 and owned_slot < state_slots:
                owner = owned_slot
            # Keep all requests for the same slot on one worker in request order.
            if pl.cast(owner, pl.INDEX) % stride == _core:
                accepted = pl.cast(0, pl.INT32)
                ids = pl.tile.full([1, 8], dtype=pl.INT32, value=-1)
                anchor = pl.cast(0, pl.INT32)
                can_draft = pl.cast(0, pl.INT32)
                next_token = pl.cast(0, pl.INT64)
                slot = pl.cast(0, pl.INT32)
                slot = owned_slot
                width = pl.cast(0, pl.INT32)
                width = pl.read(cached_widths, [0, request])
                if slot >= 0 and slot < state_slots and (width > 0) and (width <= DECODE_SEQ):
                    meta_row = pl.load(state_meta, [slot, 0], [1, 16], [1, STATE_META_WIDTH])
                    valid = pl.read(meta_row, [0, STATE_VALID])
                    generation = pl.read(meta_row, [0, STATE_GENERATION])
                    expected = pl.cast(0, pl.INT32)
                    expected = pl.read(cached_generations, [0, request])
                    if valid == 1 and generation == expected:
                        anchor = pl.read(meta_row, [0, STATE_ANCHOR])
                        limit = pl.read(meta_row, [0, STATE_LIMIT])
                        count = pl.read(meta_row, [0, STATE_DRAFT_COUNT])
                        count = pl.max(pl.min(count, width - 1), 0)
                        matched = pl.cast(0, pl.INT32)
                        still_matching = pl.cast(1, pl.INT32)
                        for offset in pl.range(DSPARK_QUERY_WIDTH):
                            if offset < count and still_matching == 1:
                                decision = pl.read(sampled_ids, [request * DECODE_SEQ + offset, 1])
                                if decision == 1:
                                    matched = pl.cast(offset + 1, pl.INT32)
                                else:
                                    still_matching = pl.cast(0, pl.INT32)
                        if use_accept_control:
                            forced = pl.read(forced_accept_counts, [request])
                            if forced > 0 and forced <= count + 1:
                                matched = pl.cast(forced - 1, pl.INT32)
                        accepted = pl.cast(matched + 1, pl.INT32)
                        next_token = pl.cast(pl.read(sampled_ids, [request * DECODE_SEQ + matched, 0]), pl.INT64)
                        old_tokens = pl.load(state_tokens, [slot, 0], [1, 8], [1, STATE_TOKEN_WIDTH])
                        # The accepted prefix must match the proposals used for KV and Engram history.
                        for offset in pl.range(matched):
                            proposal = pl.cast(pl.tile.read(old_tokens, [0, offset + 1]), pl.INT32)
                            pl.tile.write(ids, [0, offset], proposal)
                        pl.tile.write(ids, [0, matched], pl.cast(next_token, pl.INT32))
                        new_history = pl.tile.create([1, 8], pl.INT32)
                        for hist_idx in pl.unroll(STATE_ENGRAM_HISTORY_WIDTH):
                            if matched >= hist_idx:
                                hist_token = pl.cast(
                                    pl.tile.read(old_tokens, [0, matched - hist_idx]), pl.INT32
                                )
                            else:
                                hist_token = pl.read(
                                    meta_row, [0, STATE_ENGRAM_HISTORY_START + hist_idx - matched - 1]
                                )
                            pl.tile.write(new_history, [0, hist_idx], hist_token)
                        pl.store(
                            pl.set_validshape(new_history, 1, STATE_ENGRAM_HISTORY_WIDTH),
                            [slot, STATE_ENGRAM_HISTORY_START],
                            state_meta,
                        )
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
                element_accepted_counts = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(element_accepted_counts, [0, 0], accepted)
                pl.store(pl.set_validshape(element_accepted_counts, 1, 1), [0, request], flat_accepted_counts)
                element_num_sampled = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(element_num_sampled, [0, 0], pl.cast(accepted * can_draft, pl.INT32))
                pl.store(pl.set_validshape(element_num_sampled, 1, 1), [0, request], flat_num_sampled)
                element_last_sampled = pl.tile.create([1, 4], pl.INT64)
                pl.tile.write(element_last_sampled, [0, 0], next_token)
                pl.store(pl.set_validshape(element_last_sampled, 1, 1), [0, request], flat_last_sampled)
                element_anchor_ids = pl.tile.create([1, 4], pl.INT64)
                pl.tile.write(element_anchor_ids, [0, 0], next_token)
                pl.store(pl.set_validshape(element_anchor_ids, 1, 1), [0, request], flat_anchor_ids)
                first = pl.cast((anchor + accepted) * can_draft, pl.INT32)
                element_first_query_positions = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(element_first_query_positions, [0, 0], first)
                pl.store(pl.set_validshape(element_first_query_positions, 1, 1), [0, request], flat_first_query_positions)

                context_base = request * DECODE_SEQ
                query_base = request * DSPARK_QUERY_WIDTH
                context_skip = pl.min(DECODE_SEQ, pl.max(0, -anchor))
                context_start = pl.max(anchor, 0)
                context_count = pl.max(0, pl.min(accepted - context_skip, rope_rows - context_start)) * can_draft
                # Zero any rows outside the valid RoPE interval.
                if context_count < DECODE_SEQ:
                    zero_context = pl.tile.full([DECODE_SEQ, ROPE_HALF], dtype=pl.FP32, value=0.0)
                    pl.store(zero_context, [context_base, 0], context_rope_cos)
                    pl.store(zero_context, [context_base, 0], context_rope_sin)
                if context_count > 0:
                    cos_context = pl.load(
                        rope_table, [context_start, 0], [DECODE_SEQ, ROPE_HALF], [context_count, ROPE_HALF],
                    )
                    sin_context = pl.load(
                        rope_table, [context_start, ROPE_HALF], [DECODE_SEQ, ROPE_HALF], [context_count, ROPE_HALF],
                    )
                    pl.store(cos_context, [context_base + context_skip, 0], context_rope_cos)
                    pl.store(sin_context, [context_base + context_skip, 0], context_rope_sin)
                query_count = pl.max(0, pl.min(DSPARK_QUERY_WIDTH, rope_rows - first))
                if first <= 0 or query_count < DSPARK_QUERY_WIDTH:
                    zero_query = pl.tile.full([DSPARK_QUERY_WIDTH, ROPE_HALF], dtype=pl.FP32, value=0.0)
                    pl.store(zero_query, [query_base, 0], query_rope_cos)
                    pl.store(zero_query, [query_base, 0], query_rope_sin)
                if first > 0 and query_count > 0:
                    cos_query = pl.load(rope_table, [first, 0], [DSPARK_QUERY_WIDTH, ROPE_HALF], [query_count, ROPE_HALF])
                    sin_query = pl.load(rope_table, [first, ROPE_HALF], [DSPARK_QUERY_WIDTH, ROPE_HALF], [query_count, ROPE_HALF])
                    pl.store(cos_query, [query_base, 0], query_rope_cos)
                    pl.store(sin_query, [query_base, 0], query_rope_sin)
                pl.store(pl.set_validshape(ids, 1, DECODE_SEQ), [request, 0], accepted_ids)

                for layer in pl.range(DSPARK_DRAFT_LAYERS):
                    context_slot_tile = pl.tile.full([1, 8], dtype=pl.INT64, value=-1)
                    if context_count > 0 and table_blocks > 0:
                        # A verification block spans at most two KV pages.
                        start_page = context_start // BLOCK_SIZE
                        end_page = (context_start + context_count - 1) // BLOCK_SIZE
                        start_block = pl.read(block_tables, [layer, request, start_page % table_blocks])
                        end_block = start_block
                        if end_page != start_page:
                            end_block = pl.read(block_tables, [layer, request, end_page % table_blocks])
                        for offset in pl.range(context_count):
                            position = context_start + offset
                            block = start_block
                            if position // BLOCK_SIZE != start_page:
                                block = end_block
                            if block >= 0:
                                context_slot = pl.cast(block * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT64)
                                pl.tile.write(context_slot_tile, [0, context_skip + offset], context_slot)
                    pl.store(pl.set_validshape(context_slot_tile, 1, DECODE_SEQ), [layer, context_base], context_slots)
    return target_hidden_padded[:MAX_TOKEN, :]



@pl.jit.inline(auto_scope=False)
def decode_publish(
    local_x_hc: pl.Tensor[[MAX_TOKEN_PADDED, HC_MULT, D], pl.BF16],
    local_pre_mix: pl.Tensor[[MAX_TOKEN_PADDED, HC_MULT], pl.FP32],
    local_target_hidden: pl.Tensor[[MAX_TOKEN_PADDED, MAIN_IN], pl.BF16],
    moe_tokens: pl.Scalar[pl.INT32],
    local_position_ids: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT32],
    local_request_ids: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT32],
    local_window_slots: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT32],
    local_window_indices: pl.Tensor[[MAX_TOKEN_PADDED, WINDOW], pl.INT32],
    local_c2a_slots: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT64],
    local_c1a_slots: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT64],
    local_query_starts: pl.Tensor[[DECODE_BATCH + 1], pl.INT32],
    x_hc: pl.Tensor[[MAX_TOKEN_PADDED, HC_MULT, D], pl.BF16],
    pre_mix: pl.Tensor[[MAX_TOKEN_PADDED, HC_MULT], pl.FP32],
    target_hidden: pl.Tensor[[MAX_TOKEN_PADDED, MAIN_IN], pl.BF16],
    position_ids: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT32],
    request_ids: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT32],
    window_slots: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT64],
    window_indices: pl.Tensor[[MAX_TOKEN_PADDED, WINDOW], pl.INT32],
    c2a_slots: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT64],
    c1a_slots: pl.Tensor[[MAX_TOKEN_PADDED], pl.INT64],
    query_starts: pl.Tensor[[DECODE_BATCH + 1], pl.INT32],
):
    """Publish target backbone hidden states and decode metadata."""
    published_x = pl.reshape(x_hc, [MAX_TOKEN_PADDED, HC_MULT * D])
    source_x = pl.reshape(local_x_hc, [MAX_TOKEN_PADDED, HC_MULT * D])
    source_mix = pl.reshape(local_pre_mix, [1, MAX_TOKEN_PADDED * HC_MULT])
    published_mix = pl.reshape(pre_mix, [1, MAX_TOKEN_PADDED * HC_MULT])
    source_positions = pl.reshape(local_position_ids, [1, MAX_TOKEN_PADDED])
    published_positions = pl.reshape(position_ids, [1, MAX_TOKEN_PADDED])
    source_requests = pl.reshape(local_request_ids, [1, MAX_TOKEN_PADDED])
    published_requests = pl.reshape(request_ids, [1, MAX_TOKEN_PADDED])
    source_window_slots = pl.reshape(local_window_slots, [1, MAX_TOKEN_PADDED])
    published_window_slots = pl.reshape(window_slots, [1, MAX_TOKEN_PADDED])
    source_c2a_slots = pl.reshape(local_c2a_slots, [1, MAX_TOKEN_PADDED])
    published_c2a_slots = pl.reshape(c2a_slots, [1, MAX_TOKEN_PADDED])
    source_c1a_slots = pl.reshape(local_c1a_slots, [1, MAX_TOKEN_PADDED])
    published_c1a_slots = pl.reshape(c1a_slots, [1, MAX_TOKEN_PADDED])
    source_starts = pl.reshape(local_query_starts, [1, PREPARE_STARTS])
    published_starts = pl.reshape(query_starts, [1, PREPARE_STARTS])
    workers = pl.min(MAX_TOKEN_PADDED, pl.system.available_aiv_count())
    for block in pl.spmd(workers, name_hint="decode_publish"):
        for row in pl.range(block, MAX_TOKEN_PADDED, pl.tile.get_block_num()):
            hidden_tile = pl.load(source_x, [row, 0], [1, HC_MULT * D])
            pl.store(hidden_tile, [row, 0], published_x)
            if row < moe_tokens:
                target_tile = pl.load(local_target_hidden, [row, 0], [1, MAIN_IN])
                pl.store(target_tile, [row, 0], target_hidden)
            else:
                padding = pl.tile.full([1, MAIN_IN], dtype=pl.BF16, value=0.0)
                pl.store(padding, [row, 0], target_hidden)
            indices_tile = pl.load(local_window_indices, [row, 0], [1, WINDOW])
            pl.store(indices_tile, [row, 0], window_indices)

        metadata_stride = pl.tile.get_block_num() * PUBLISH_META_TILE
        for row in pl.range(block * PUBLISH_META_TILE, MAX_TOKEN_PADDED, metadata_stride):
            mix_offset = row * HC_MULT
            mix = pl.load(source_mix, [0, mix_offset], [1, PUBLISH_META_TILE * HC_MULT])
            pl.store(mix, [0, mix_offset], published_mix)
            positions = pl.load(source_positions, [0, row], [1, PUBLISH_META_TILE])
            pl.store(positions, [0, row], published_positions)
            requests = pl.load(source_requests, [0, row], [1, PUBLISH_META_TILE])
            pl.store(requests, [0, row], published_requests)
            c2a = pl.load(source_c2a_slots, [0, row], [1, PUBLISH_META_TILE])
            pl.store(c2a, [0, row], published_c2a_slots)
            c1a = pl.load(source_c1a_slots, [0, row], [1, PUBLISH_META_TILE])
            pl.store(c1a, [0, row], published_c1a_slots)
            int_slots = pl.load(source_window_slots, [0, row], [1, PUBLISH_META_TILE])
            long_slots = pl.tile.create([1, PUBLISH_META_TILE], pl.INT64)
            for lane in pl.range(PUBLISH_META_TILE):
                slot = pl.cast(pl.tile.read(int_slots, [0, lane]), pl.INT64)
                pl.tile.write(long_slots, [0, lane], slot)
            pl.store(long_slots, [0, row], published_window_slots)

        for request in pl.range(block * PUBLISH_META_TILE, PREPARE_STARTS, metadata_stride):
            active = pl.min(PUBLISH_META_TILE, PREPARE_STARTS - request)
            starts = pl.load(source_starts, [0, request], [1, PUBLISH_META_TILE], valid_shape=[1, active])
            pl.store(starts, [0, request], published_starts)
