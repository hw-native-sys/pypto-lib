# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Device-side metadata preparation, greedy acceptance, and multi-slot draft helpers for A3 DSpark."""

import pypto.language as pl

import config as C
from config import BLOCK_SIZE, STATE_BLOCKS_DYN, DSPARK as S, FLASH as M
from input_pack import VOCAB_DYN, init_identity_pre_mix, pack_x_hc
from qkv_proj_rope import ROPE_ROWS_DYN
from sparse_attention import attention_tile


# Dynamic table dimensions.
WINDOW_TABLE_DYN = pl.dynamic("A3_DSPARK_WINDOW_TABLE_DYN")
C2A_TABLE_DYN = pl.dynamic("A3_DSPARK_C2A_TABLE_DYN")
C1A_TABLE_DYN = pl.dynamic("A3_DSPARK_C1A_TABLE_DYN")
DRAFT_CACHE_ROWS_DYN = pl.dynamic("A3_DSPARK_DRAFT_CACHE_ROWS_DYN")

# Per-DP request capacity aligned to C.DECODE_CAPACITY (16 -> 2 reqs, 32 -> 4 reqs, 80 -> 12 reqs).
DSPARK_MAX_REQS = 2 if C.DECODE_CAPACITY <= 16 else (4 if C.DECODE_CAPACITY <= 32 else 12)
DRAFT_QUERY_ROWS = S.query_rows  # 5
VERIFY_ROWS = S.verify_rows  # 6
DRAFT_ACTIVE_MAX = DSPARK_MAX_REQS * DRAFT_QUERY_ROWS  # 10, 20, or 60
DRAFT_CAPACITY = C.DECODE_CAPACITY  # 16, 32, or 80
TARGET_ACTIVE_MAX = DSPARK_MAX_REQS * VERIFY_ROWS  # 12, 24, or 72
TARGET_CAPACITY = C.DECODE_CAPACITY  # 16, 32, or 80

# Persistent device slot state layout (mirrors A5 decode_metadata).
STATE_VALID = 0
STATE_GENERATION = 1
STATE_ANCHOR = 2
STATE_COMMITTED = 3
STATE_DRAFT_COUNT = 4
STATE_LIMIT = 5
STATE_ENGRAM_HISTORY_START = 6
STATE_ENGRAM_HISTORY_WIDTH = 3
STATE_META_WIDTH = STATE_ENGRAM_HISTORY_START + STATE_ENGRAM_HISTORY_WIDTH  # 9
STATE_META_STORAGE = 16
STATE_TOKEN_WIDTH = VERIFY_ROWS  # 6
STATE_TOKEN_STORAGE = 8

# Model dimensions.
D = M.hidden_size
HC_MULT = M.hc_mult
HEAD_DIM = M.head_dim
ROPE_HALF = M.qk_rope_head_dim // 2
WINDOW = M.sliding_window  # 128
DRAFT_LAYERS = S.layers  # 3
DRAFT_CONTEXT_ROWS = S.context_rows  # 128
DRAFT_CONTEXT_PAGES = S.context_pages  # 3
DRAFT_LAYER_STRIDE = DRAFT_CONTEXT_PAGES * BLOCK_SIZE  # 384
DRAFT_SLOT_STRIDE = DRAFT_LAYERS * DRAFT_LAYER_STRIDE  # 1152
DRAFT_ATTENTION_INDICES = S.attention_indices  # 192
DSPARK_NOISE_TOKEN_ID = 128799
DRAFT_HEAD_TILE = 16
DRAFT_KEY_TILE = 64
DRAFT_LOCAL_H = M.num_attention_heads // C.TP_SIZE
N_LAYERS = M.num_hidden_layers
INDEX_DIM = M.index_head_dim
KV_SOURCE_COUNT = 4
C2A_SOURCE_COUNT = 3

# Per-request in-graph seed & partial-page reset payload layout (16 x INT64).
SEED_PAYLOAD_WIDTH = 16
SEED_VALID = 0
SEED_ANCHOR_TOKEN = 1
SEED_GENERATION = 2
SEED_ANCHOR_POS = 3
SEED_LIMIT = 4
SEED_ENGRAM_0 = 5
SEED_ENGRAM_1 = 6
SEED_ENGRAM_2 = 7
SEED_WIN_BLOCK = 8
SEED_WIN_FIRST = 9
SEED_C2A_BLOCK = 10
SEED_C2A_FIRST = 11
SEED_C1A_BLOCK = 12
SEED_C1A_FIRST = 13


@pl.jit.inline(auto_scope=False)
def dspark_apply_seeds(
    slot_ids: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    seed_payload: pl.Tensor[[DSPARK_MAX_REQS, SEED_PAYLOAD_WIDTH], pl.INT64],
    state_tokens: pl.Tensor[[STATE_BLOCKS_DYN, STATE_TOKEN_STORAGE], pl.INT64],
    state_meta: pl.Tensor[[STATE_BLOCKS_DYN, STATE_META_STORAGE], pl.INT32],
    window_cache_pool: pl.Tensor,
    window_cache_scale_pool: pl.Tensor,
    compressed_cache_pool: pl.Tensor,
    compressed_cache_scale_pool: pl.Tensor,
    index_cache_pool: pl.Tensor,
    index_cache_scale_pool: pl.Tensor,
):
    """Apply in-graph slot seeding and partial-page trailing resets without host device_control drains."""
    any_seed = pl.cast(0, pl.INT32)
    any_reset = pl.cast(0, pl.INT32)
    for req in pl.range(DSPARK_MAX_REQS):
        if pl.read(seed_payload, [req, SEED_VALID]) != 0:
            any_seed = pl.cast(1, pl.INT32)
            if (
                pl.read(seed_payload, [req, SEED_WIN_BLOCK]) >= 0
                or pl.read(seed_payload, [req, SEED_C2A_BLOCK]) >= 0
                or pl.read(seed_payload, [req, SEED_C1A_BLOCK]) >= 0
            ):
                any_reset = pl.cast(1, pl.INT32)
    if any_seed != 0:
        state_blocks = pl.tensor.dim(state_meta, 0)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="a3_dspark_seed_state"):
            for req in pl.range(DSPARK_MAX_REQS):
                if pl.read(seed_payload, [req, SEED_VALID]) != 0:
                    slot = pl.read(slot_ids, [req])
                    if slot >= 0 and slot < state_blocks:
                        tok_tile = pl.reinterpret_view(
                            pl.tile.full([1, STATE_TOKEN_STORAGE * 2], dtype=pl.INT32, value=0),
                            pl.INT64,
                        )
                        pl.tile.write(tok_tile, [0, 0], pl.read(seed_payload, [req, SEED_ANCHOR_TOKEN]))
                        pl.store(tok_tile, [slot, 0], state_tokens)
                        meta_tile = pl.tile.full([1, STATE_META_STORAGE], dtype=pl.INT32, value=0)
                        pl.tile.write(meta_tile, [0, STATE_VALID], pl.cast(1, pl.INT32))
                        pl.tile.write(
                            meta_tile, [0, STATE_GENERATION],
                            pl.cast(pl.read(seed_payload, [req, SEED_GENERATION]), pl.INT32),
                        )
                        anchor_pos = pl.cast(pl.read(seed_payload, [req, SEED_ANCHOR_POS]), pl.INT32)
                        pl.tile.write(meta_tile, [0, STATE_ANCHOR], anchor_pos)
                        pl.tile.write(meta_tile, [0, STATE_COMMITTED], anchor_pos)
                        pl.tile.write(meta_tile, [0, STATE_DRAFT_COUNT], pl.cast(0, pl.INT32))
                        pl.tile.write(
                            meta_tile, [0, STATE_LIMIT],
                            pl.cast(pl.read(seed_payload, [req, SEED_LIMIT]), pl.INT32),
                        )
                        pl.tile.write(
                            meta_tile, [0, STATE_ENGRAM_HISTORY_START],
                            pl.cast(pl.read(seed_payload, [req, SEED_ENGRAM_0]), pl.INT32),
                        )
                        pl.tile.write(
                            meta_tile, [0, STATE_ENGRAM_HISTORY_START + 1],
                            pl.cast(pl.read(seed_payload, [req, SEED_ENGRAM_1]), pl.INT32),
                        )
                        pl.tile.write(
                            meta_tile, [0, STATE_ENGRAM_HISTORY_START + 2],
                            pl.cast(pl.read(seed_payload, [req, SEED_ENGRAM_2]), pl.INT32),
                        )
                        pl.store(meta_tile, [slot, 0], state_meta)
    if any_reset != 0:
        win_total = pl.tensor.dim(window_cache_pool, 0)
        win_blocks = win_total // N_LAYERS
        cmp_total = pl.tensor.dim(compressed_cache_pool, 0)
        cmp_blocks = cmp_total // KV_SOURCE_COUNT
        idx_total = pl.tensor.dim(index_cache_pool, 0)
        idx_blocks = idx_total // KV_SOURCE_COUNT
        win_flat = pl.reshape(window_cache_pool, [win_total * BLOCK_SIZE, HEAD_DIM])
        win_scale_flat = pl.reshape(window_cache_scale_pool, [win_total * BLOCK_SIZE, HEAD_DIM // 32])
        cmp_flat = pl.reshape(compressed_cache_pool, [cmp_total * BLOCK_SIZE, HEAD_DIM // 2])
        cmp_scale_flat = pl.reshape(compressed_cache_scale_pool, [cmp_total * BLOCK_SIZE, HEAD_DIM // 16])
        idx_flat = pl.reshape(index_cache_pool, [idx_total * BLOCK_SIZE, INDEX_DIM // 2])
        idx_scale_pages = pl.reshape(index_cache_scale_pool, [idx_total, BLOCK_SIZE * 4])
        reset_workers = pl.max(1, pl.min(N_LAYERS + KV_SOURCE_COUNT, pl.system.available_aiv_count()))
        with pl.spmd(reset_workers, name_hint="a3_dspark_reset_partial_pages"):
            worker = pl.tile.get_block_idx()
            zero_win = pl.reinterpret_view(pl.tile.full([1, HEAD_DIM // 2], dtype=pl.INT16, value=0), pl.UINT8)
            zero_win_s = pl.tile.full([1, HEAD_DIM // 32], dtype=pl.BF16, value=0.0)
            zero_cmp = pl.reinterpret_view(pl.tile.full([1, HEAD_DIM // 4], dtype=pl.INT16, value=0), pl.UINT8)
            zero_cmp_s = pl.tile.full([1, HEAD_DIM // 16], dtype=pl.BF16, value=0.0)
            zero_idx = pl.reinterpret_view(pl.tile.full([1, INDEX_DIM // 4], dtype=pl.INT16, value=0), pl.UINT8)
            for req in pl.range(DSPARK_MAX_REQS):
                if pl.read(seed_payload, [req, SEED_VALID]) != 0:
                    win_blk = pl.cast(pl.read(seed_payload, [req, SEED_WIN_BLOCK]), pl.INT32)
                    win_first = pl.cast(pl.read(seed_payload, [req, SEED_WIN_FIRST]), pl.INT32)
                    c2a_blk = pl.cast(pl.read(seed_payload, [req, SEED_C2A_BLOCK]), pl.INT32)
                    c2a_first = pl.cast(pl.read(seed_payload, [req, SEED_C2A_FIRST]), pl.INT32)
                    c1a_blk = pl.cast(pl.read(seed_payload, [req, SEED_C1A_BLOCK]), pl.INT32)
                    c1a_first = pl.cast(pl.read(seed_payload, [req, SEED_C1A_FIRST]), pl.INT32)
                    for task_id in pl.range(worker, N_LAYERS + KV_SOURCE_COUNT, reset_workers):
                        if task_id < N_LAYERS:
                            if win_blk >= 0 and win_blk < win_blocks and win_first < BLOCK_SIZE:
                                page_row0 = (task_id * win_blocks + win_blk) * BLOCK_SIZE
                                for row in pl.range(win_first, BLOCK_SIZE):
                                    pl.store(zero_win, [page_row0 + row, 0], win_flat)
                                    pl.store(zero_win_s, [page_row0 + row, 0], win_scale_flat)
                        else:
                            src = task_id - N_LAYERS
                            blk = c2a_blk
                            first = c2a_first
                            if src >= C2A_SOURCE_COUNT:
                                blk = c1a_blk
                                first = c1a_first
                            if blk >= 0 and first < BLOCK_SIZE:
                                if blk < cmp_blocks:
                                    page_id = src * cmp_blocks + blk
                                    page_row0 = page_id * BLOCK_SIZE
                                    for row in pl.range(first, BLOCK_SIZE):
                                        pl.store(zero_cmp, [page_row0 + row, 0], cmp_flat)
                                        pl.store(zero_cmp_s, [page_row0 + row, 0], cmp_scale_flat)
                                if blk < idx_blocks:
                                    idx_page_id = src * idx_blocks + blk
                                    idx_page_row0 = idx_page_id * BLOCK_SIZE
                                    for row in pl.range(first, BLOCK_SIZE):
                                        pl.store(zero_idx, [idx_page_row0 + row, 0], idx_flat)
                                    scale_u8 = pl.tile.load(idx_scale_pages, [idx_page_id, 0], [1, BLOCK_SIZE * 4])
                                    scale_u16 = pl.reinterpret_view(scale_u8, pl.UINT16)
                                    fill_127 = pl.cast(32639, pl.UINT16)
                                    for row in pl.range(first, BLOCK_SIZE):
                                        pl.tile.write(scale_u16, [0, row * 2], fill_127)
                                        pl.tile.write(scale_u16, [0, row * 2 + 1], fill_127)
                                    pl.store(
                                        pl.reinterpret_view(scale_u16, pl.UINT8), [idx_page_id, 0], idx_scale_pages
                                    )


@pl.jit.inline(auto_scope=False)
def dspark_prepare_propose(
    slot_ids: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    generations: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    can_speculate: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    state_tokens: pl.Tensor[[STATE_BLOCKS_DYN, STATE_TOKEN_STORAGE], pl.INT64],
    state_meta: pl.Tensor[[STATE_BLOCKS_DYN, STATE_META_STORAGE], pl.INT32],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    draft_embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    draft_x_hc: pl.Tensor,
    draft_pre_mix: pl.Tensor,
    draft_rope_cos: pl.Tensor[[DRAFT_CAPACITY, ROPE_HALF], pl.FP32],
    draft_rope_sin: pl.Tensor[[DRAFT_CAPACITY, ROPE_HALF], pl.FP32],
    draft_slots: pl.Tensor[[DRAFT_CAPACITY], pl.INT64],
    draft_indices: pl.Tensor[[DRAFT_CAPACITY, DRAFT_ATTENTION_INDICES], pl.INT32],
    proposal_active: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    anchor_tokens: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    draft_active_tokens: pl.Scalar[pl.INT32],
    noise_token_id: pl.constexpr = DSPARK_NOISE_TOKEN_ID,
):
    """Build batched drafter inputs, RoPE rows, and slot-indexed draft KV metadata on device."""
    state_blocks = pl.tensor.dim(state_meta, 0)
    rope_rows = pl.tensor.dim(freqs_cos, 1)
    draft_token_ids = pl.create_tensor([DRAFT_CAPACITY], dtype=pl.INT64)
    flat_token_ids = pl.reshape(draft_token_ids, [1, DRAFT_CAPACITY])
    flat_slots = pl.reshape(draft_slots, [1, DRAFT_CAPACITY])
    flat_active = pl.reshape(proposal_active, [1, DSPARK_MAX_REQS])
    flat_anchors = pl.reshape(anchor_tokens, [1, DSPARK_MAX_REQS])
    # Give every draft row a single owner block: each request block exclusively initializes
    # or populates its DRAFT_QUERY_ROWS slice, while core 0 initializes trailing padding rows.
    workers = pl.max(1, pl.min(DSPARK_MAX_REQS, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="a3_dspark_prepare_propose"):
        core = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        zero_rope = pl.tile.full([1, ROPE_HALF], dtype=pl.FP32, value=0.0)
        empty_indices = pl.tile.full([1, DRAFT_ATTENTION_INDICES], dtype=pl.INT32, value=-1)
        if core == 0:
            for row in pl.range(DRAFT_ACTIVE_MAX, DRAFT_CAPACITY):
                pl.store(zero_rope, [row, 0], draft_rope_cos)
                pl.store(zero_rope, [row, 0], draft_rope_sin)
                pl.store(empty_indices, [row, 0], draft_indices)
                t_elem = pl.tile.create([1, 4], pl.INT64)
                pl.tile.write(t_elem, [0, 0], pl.cast(0, pl.INT64))
                pl.store(pl.set_validshape(t_elem, 1, 1), [0, row], flat_token_ids)
                s_elem = pl.tile.create([1, 4], pl.INT64)
                pl.tile.write(s_elem, [0, 0], pl.cast(-1, pl.INT64))
                pl.store(pl.set_validshape(s_elem, 1, 1), [0, row], flat_slots)
        for req in pl.range(core, DSPARK_MAX_REQS, stride):
            active_flag = pl.cast(0, pl.INT32)
            anchor_tok = pl.cast(0, pl.INT32)
            slot = pl.read(slot_ids, [req])
            spec_ok = pl.read(can_speculate, [req])
            base = req * DRAFT_QUERY_ROWS
            if draft_active_tokens > 0 and spec_ok == 1 and slot >= 0 and slot < state_blocks:
                header = pl.load(state_meta, [slot, 0], [1, STATE_META_STORAGE], [1, STATE_META_WIDTH])
                valid = pl.tile.read(header, [0, STATE_VALID])
                generation = pl.tile.read(header, [0, STATE_GENERATION])
                expected = pl.read(generations, [req])
                anchor_pos = pl.tile.read(header, [0, STATE_ANCHOR])
                limit = pl.tile.read(header, [0, STATE_LIMIT])
                if (
                    valid == 1
                    and generation == expected
                    and anchor_pos >= 0
                    and anchor_pos + VERIFY_ROWS <= limit
                    and anchor_pos + DRAFT_QUERY_ROWS <= rope_rows
                ):
                    active_flag = pl.cast(1, pl.INT32)
                    tok_tile = pl.load(state_tokens, [slot, 0], [1, STATE_TOKEN_STORAGE], [1, STATE_TOKEN_WIDTH])
                    anchor_tok = pl.cast(pl.tile.read(tok_tile, [0, 0]), pl.INT32)
                    slot_base = slot * DRAFT_SLOT_STRIDE
                    first = pl.max(0, anchor_pos - DRAFT_CONTEXT_ROWS)
                    total_keys = anchor_pos + DRAFT_QUERY_ROWS - first
                    idx_tile = pl.tile.full([1, DRAFT_ATTENTION_INDICES], dtype=pl.INT32, value=-1)
                    for k in pl.range(total_keys):
                        kp = first + k
                        ring_row = ((kp // BLOCK_SIZE) % DRAFT_CONTEXT_PAGES) * BLOCK_SIZE + kp % BLOCK_SIZE
                        pl.tile.write(idx_tile, [0, k], pl.cast(slot_base + ring_row, pl.INT32))
                    for q in pl.range(DRAFT_QUERY_ROWS):
                        row = base + q
                        qpos = anchor_pos + q
                        qring = ((qpos // BLOCK_SIZE) % DRAFT_CONTEXT_PAGES) * BLOCK_SIZE + qpos % BLOCK_SIZE
                        qtok = pl.cast(noise_token_id, pl.INT64)
                        if q == 0:
                            qtok = pl.cast(anchor_tok, pl.INT64)
                        qt_elem = pl.tile.create([1, 4], pl.INT64)
                        pl.tile.write(qt_elem, [0, 0], qtok)
                        pl.store(pl.set_validshape(qt_elem, 1, 1), [0, row], flat_token_ids)
                        qs_elem = pl.tile.create([1, 4], pl.INT64)
                        pl.tile.write(qs_elem, [0, 0], pl.cast(slot_base + qring, pl.INT64))
                        pl.store(pl.set_validshape(qs_elem, 1, 1), [0, row], flat_slots)
                        pl.store(idx_tile, [row, 0], draft_indices)
                        cos_row = pl.load(freqs_cos, [0, qpos, 0], [1, 1, ROPE_HALF])
                        sin_row = pl.load(freqs_sin, [0, qpos, 0], [1, 1, ROPE_HALF])
                        pl.store(pl.reshape(cos_row, [1, ROPE_HALF]), [row, 0], draft_rope_cos)
                        pl.store(pl.reshape(sin_row, [1, ROPE_HALF]), [row, 0], draft_rope_sin)
            if active_flag == 0:
                for q in pl.range(DRAFT_QUERY_ROWS):
                    row = base + q
                    pl.store(zero_rope, [row, 0], draft_rope_cos)
                    pl.store(zero_rope, [row, 0], draft_rope_sin)
                    pl.store(empty_indices, [row, 0], draft_indices)
                    t_elem = pl.tile.create([1, 4], pl.INT64)
                    pl.tile.write(t_elem, [0, 0], pl.cast(0, pl.INT64))
                    pl.store(pl.set_validshape(t_elem, 1, 1), [0, row], flat_token_ids)
                    s_elem = pl.tile.create([1, 4], pl.INT64)
                    pl.tile.write(s_elem, [0, 0], pl.cast(-1, pl.INT64))
                    pl.store(pl.set_validshape(s_elem, 1, 1), [0, row], flat_slots)
            af_elem = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(af_elem, [0, 0], active_flag)
            pl.store(pl.set_validshape(af_elem, 1, 1), [0, req], flat_active)
            an_elem = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(an_elem, [0, 0], anchor_tok)
            pl.store(pl.set_validshape(an_elem, 1, 1), [0, req], flat_anchors)
    if draft_active_tokens > 0:
        pack_x_hc(draft_token_ids, draft_embedding_weight, draft_x_hc, decode=False)
    init_identity_pre_mix(draft_pre_mix)
    return proposal_active, anchor_tokens


@pl.jit.inline(auto_scope=False)
def decode_prepare_verify(
    slot_ids: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    generations: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    proposal_active: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    draft_ids: pl.Tensor[[DSPARK_MAX_REQS, DRAFT_QUERY_ROWS], pl.INT32],
    state_tokens: pl.Tensor[[STATE_BLOCKS_DYN, STATE_TOKEN_STORAGE], pl.INT64],
    state_meta: pl.Tensor[[STATE_BLOCKS_DYN, STATE_META_STORAGE], pl.INT32],
    target_embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    window_table: pl.Tensor[[DSPARK_MAX_REQS, WINDOW_TABLE_DYN], pl.INT32],
    window_ring_lens: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    c2a_table: pl.Tensor[[DSPARK_MAX_REQS, C2A_TABLE_DYN], pl.INT32],
    c1a_table: pl.Tensor[[DSPARK_MAX_REQS, C1A_TABLE_DYN], pl.INT32],
    active_widths: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    state_block_table: pl.Tensor[[DSPARK_MAX_REQS, 1], pl.INT32],
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    position_ids: pl.Tensor[[TARGET_CAPACITY], pl.INT32],
    token_to_req_indices: pl.Tensor[[TARGET_CAPACITY], pl.INT32],
    window_slots: pl.Tensor[[TARGET_CAPACITY], pl.INT64],
    window_indices: pl.Tensor[[TARGET_CAPACITY, WINDOW], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[TARGET_CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[TARGET_CAPACITY], pl.INT64],
    query_start_loc: pl.Tensor[[DSPARK_MAX_REQS + 1], pl.INT32],
    tap_row_indices: pl.Tensor[[TARGET_CAPACITY], pl.INT32],
    verify_active_tokens: pl.Scalar[pl.INT32],
):
    """Commit proposed drafts to device state and build target verify metadata + FP32 x_hc."""
    state_blocks = pl.tensor.dim(state_meta, 0)
    c2a_pages = pl.tensor.dim(c2a_table, 1)
    c1a_pages = pl.tensor.dim(c1a_table, 1)
    padded_ids = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    flat_padded_ids = pl.reshape(padded_ids, [1, TARGET_CAPACITY])
    flat_widths = pl.reshape(active_widths, [1, DSPARK_MAX_REQS])
    flat_qstarts = pl.reshape(query_start_loc, [1, DSPARK_MAX_REQS + 1])
    flat_pos = pl.reshape(position_ids, [1, TARGET_CAPACITY])
    flat_req = pl.reshape(token_to_req_indices, [1, TARGET_CAPACITY])
    flat_wslots = pl.reshape(window_slots, [1, TARGET_CAPACITY])
    flat_c2a = pl.reshape(c2a_compressed_slots, [1, TARGET_CAPACITY])
    flat_c1a = pl.reshape(c1a_compressed_slots, [1, TARGET_CAPACITY])
    flat_taps = pl.reshape(tap_row_indices, [1, TARGET_CAPACITY])
    workers = pl.max(1, pl.min(DSPARK_MAX_REQS, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="a3_decode_prepare_verify"):
        core = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        for req in pl.range(core, DSPARK_MAX_REQS, stride):
            q_elem = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(q_elem, [0, 0], pl.cast(req * VERIFY_ROWS, pl.INT32))
            pl.store(pl.set_validshape(q_elem, 1, 1), [0, req], flat_qstarts)
            width = pl.cast(0, pl.INT32)
            state_slot = pl.cast(-1, pl.INT32)
            anchor = pl.cast(0, pl.INT32)
            tok0 = pl.cast(0, pl.INT64)
            ring_len = pl.cast(0, pl.INT32)
            slot = pl.read(slot_ids, [req])
            if verify_active_tokens > 0 and slot >= 0 and slot < state_blocks:
                header = pl.load(state_meta, [slot, 0], [1, STATE_META_STORAGE], [1, STATE_META_WIDTH])
                valid = pl.tile.read(header, [0, STATE_VALID])
                generation = pl.tile.read(header, [0, STATE_GENERATION])
                expected = pl.read(generations, [req])
                anchor_val = pl.tile.read(header, [0, STATE_ANCHOR])
                limit = pl.tile.read(header, [0, STATE_LIMIT])
                if valid == 1 and generation == expected and anchor_val >= 0 and anchor_val < limit:
                    state_slot = slot
                    anchor = anchor_val
                    ring_len = pl.read(window_ring_lens, [req])
                    has_drafts = pl.read(proposal_active, [req])
                    draft_count = pl.cast(0, pl.INT32)
                    if has_drafts == 1 and anchor + VERIFY_ROWS <= limit:
                        draft_count = pl.cast(DRAFT_QUERY_ROWS, pl.INT32)
                    width = pl.cast(1 + draft_count, pl.INT32)
                    tok_tile = pl.load(state_tokens, [slot, 0], [1, STATE_TOKEN_STORAGE], [1, STATE_TOKEN_WIDTH])
                    tok0 = pl.tile.read(tok_tile, [0, 0])
                    pl.tile.write(header, [0, STATE_DRAFT_COUNT], draft_count)
                    pl.store(pl.set_validshape(header, 1, STATE_META_WIDTH), [slot, 0], state_meta)
                    if draft_count > 0:
                        for step in pl.unroll(DRAFT_QUERY_ROWS):
                            pl.tile.write(
                                tok_tile, [0, step + 1], pl.cast(pl.read(draft_ids, [req, step]), pl.INT64)
                            )
                        pl.store(pl.set_validshape(tok_tile, 1, STATE_TOKEN_WIDTH), [slot, 0], state_tokens)
            w_elem = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(w_elem, [0, 0], width)
            pl.store(pl.set_validshape(w_elem, 1, 1), [0, req], flat_widths)
            sb_elem = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(sb_elem, [0, 0], state_slot)
            pl.store(pl.set_validshape(sb_elem, 1, 1), [req, 0], state_block_table)
            for offset in pl.range(VERIFY_ROWS):
                row = req * VERIFY_ROWS + offset
                token = pl.cast(0, pl.INT64)
                position = pl.cast(-1, pl.INT32)
                mapped_req = pl.cast(-1, pl.INT32)
                tap_row = pl.cast(-1, pl.INT32)
                w_slot = pl.cast(-1, pl.INT64)
                c2a_slot = pl.cast(-1, pl.INT64)
                c1a_slot = pl.cast(-1, pl.INT64)
                w_indices = pl.tile.full([1, WINDOW], dtype=pl.INT32, value=-1)
                if offset < width:
                    if offset == 0:
                        token = tok0
                    else:
                        token = pl.cast(pl.read(draft_ids, [req, offset - 1]), pl.INT64)
                    position = pl.cast(anchor + offset, pl.INT32)
                    mapped_req = pl.cast(req, pl.INT32)
                    tap_row = pl.cast(row, pl.INT32)
                    page = position // BLOCK_SIZE
                    if ring_len > 0:
                        w_phys = pl.read(window_table, [req, page % ring_len])
                        if w_phys >= 0:
                            w_slot = pl.cast(w_phys * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT64)
                        visible_length = pl.min(position + 1, WINDOW)
                        prefix = position - visible_length + 1
                        for wcol in pl.range(visible_length):
                            abs_pos = prefix + wcol
                            abs_page = abs_pos // BLOCK_SIZE
                            r_phys = pl.read(window_table, [req, abs_page % ring_len])
                            if r_phys >= 0:
                                pl.tile.write(
                                    w_indices, [0, wcol], pl.cast(r_phys * BLOCK_SIZE + abs_pos % BLOCK_SIZE, pl.INT32)
                                )
                    if page < c1a_pages:
                        c1a_phys = pl.read(c1a_table, [req, page])
                        if c1a_phys >= 0:
                            c1a_slot = pl.cast(c1a_phys * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT64)
                    compressed = position // 2
                    if (position + 1) % 2 == 0 and compressed // BLOCK_SIZE < c2a_pages:
                        c2a_phys = pl.read(c2a_table, [req, compressed // BLOCK_SIZE])
                        if c2a_phys >= 0:
                            c2a_slot = pl.cast(c2a_phys * BLOCK_SIZE + compressed % BLOCK_SIZE, pl.INT64)
                t_elem = pl.tile.create([1, 4], pl.INT64)
                pl.tile.write(t_elem, [0, 0], token)
                pl.store(pl.set_validshape(t_elem, 1, 1), [0, row], flat_padded_ids)
                p_elem = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(p_elem, [0, 0], position)
                pl.store(pl.set_validshape(p_elem, 1, 1), [0, row], flat_pos)
                r_elem = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(r_elem, [0, 0], mapped_req)
                pl.store(pl.set_validshape(r_elem, 1, 1), [0, row], flat_req)
                ws_elem = pl.tile.create([1, 4], pl.INT64)
                pl.tile.write(ws_elem, [0, 0], w_slot)
                pl.store(pl.set_validshape(ws_elem, 1, 1), [0, row], flat_wslots)
                c2_elem = pl.tile.create([1, 4], pl.INT64)
                pl.tile.write(c2_elem, [0, 0], c2a_slot)
                pl.store(pl.set_validshape(c2_elem, 1, 1), [0, row], flat_c2a)
                c1_elem = pl.tile.create([1, 4], pl.INT64)
                pl.tile.write(c1_elem, [0, 0], c1a_slot)
                pl.store(pl.set_validshape(c1_elem, 1, 1), [0, row], flat_c1a)
                tp_elem = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(tp_elem, [0, 0], tap_row)
                pl.store(pl.set_validshape(tp_elem, 1, 1), [0, row], flat_taps)
                pl.store(w_indices, [row, 0], window_indices)
        if core == 0:
            q_end = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(q_end, [0, 0], pl.cast(DSPARK_MAX_REQS * VERIFY_ROWS, pl.INT32))
            pl.store(pl.set_validshape(q_end, 1, 1), [0, DSPARK_MAX_REQS], flat_qstarts)
            pad_w_indices = pl.tile.full([1, WINDOW], dtype=pl.INT32, value=-1)
            pad_t = pl.tile.create([1, 4], pl.INT64)
            pl.tile.write(pad_t, [0, 0], pl.cast(0, pl.INT64))
            pad_i32 = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(pad_i32, [0, 0], pl.cast(-1, pl.INT32))
            pad_i64 = pl.tile.create([1, 4], pl.INT64)
            pl.tile.write(pad_i64, [0, 0], pl.cast(-1, pl.INT64))
            for row in pl.range(TARGET_ACTIVE_MAX, TARGET_CAPACITY):
                pl.store(pl.set_validshape(pad_t, 1, 1), [0, row], flat_padded_ids)
                pl.store(pl.set_validshape(pad_i32, 1, 1), [0, row], flat_pos)
                pl.store(pl.set_validshape(pad_i32, 1, 1), [0, row], flat_req)
                pl.store(pl.set_validshape(pad_i64, 1, 1), [0, row], flat_wslots)
                pl.store(pl.set_validshape(pad_i64, 1, 1), [0, row], flat_c2a)
                pl.store(pl.set_validshape(pad_i64, 1, 1), [0, row], flat_c1a)
                pl.store(pl.set_validshape(pad_i32, 1, 1), [0, row], flat_taps)
                pl.store(pad_w_indices, [row, 0], window_indices)
    if verify_active_tokens > 0:
        pack_x_hc(padded_ids, target_embedding_weight, x_hc, decode=True)
    init_identity_pre_mix(pre_mix)
    return active_widths


@pl.jit.inline(auto_scope=False)
def decode_accept_greedy(
    slot_ids: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    generations: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    active_widths: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    target_sampled_ids: pl.Tensor[[TARGET_CAPACITY, 8], pl.INT32],
    state_tokens: pl.Tensor[[STATE_BLOCKS_DYN, STATE_TOKEN_STORAGE], pl.INT64],
    state_meta: pl.Tensor[[STATE_BLOCKS_DYN, STATE_META_STORAGE], pl.INT32],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    accepted_ids: pl.Tensor[[DSPARK_MAX_REQS, VERIFY_ROWS], pl.INT32],
    accepted_counts: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    last_sampled: pl.Tensor[[DSPARK_MAX_REQS], pl.INT64],
    ctx_slots: pl.Tensor[[TARGET_CAPACITY], pl.INT64],
    ctx_rope_cos: pl.Tensor[[TARGET_CAPACITY, ROPE_HALF], pl.FP32],
    ctx_rope_sin: pl.Tensor[[TARGET_CAPACITY, ROPE_HALF], pl.FP32],
):
    """Accept greedy verified prefix, advance device state/Engram history, and stage context slots."""
    state_blocks = pl.tensor.dim(state_meta, 0)
    rope_rows = pl.tensor.dim(freqs_cos, 1)
    flat_counts = pl.reshape(accepted_counts, [1, DSPARK_MAX_REQS])
    flat_last = pl.reshape(last_sampled, [1, DSPARK_MAX_REQS])
    flat_ctx_slots = pl.reshape(ctx_slots, [1, TARGET_CAPACITY])
    workers = pl.max(1, pl.min(TARGET_CAPACITY, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="a3_decode_accept_init"):
        core = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        zero_rope = pl.tile.full([1, ROPE_HALF], dtype=pl.FP32, value=0.0)
        for row in pl.range(core, TARGET_CAPACITY, stride):
            cs_elem = pl.tile.create([1, 4], pl.INT64)
            pl.tile.write(cs_elem, [0, 0], pl.cast(-1, pl.INT64))
            pl.store(pl.set_validshape(cs_elem, 1, 1), [0, row], flat_ctx_slots)
            pl.store(zero_rope, [row, 0], ctx_rope_cos)
            pl.store(zero_rope, [row, 0], ctx_rope_sin)
    accept_workers = pl.max(1, pl.min(DSPARK_MAX_REQS, pl.system.available_aiv_count()))
    with pl.spmd(accept_workers, name_hint="a3_decode_accept_greedy"):
        core = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        for req in pl.range(core, DSPARK_MAX_REQS, stride):
            accepted = pl.cast(0, pl.INT32)
            next_token = pl.cast(0, pl.INT64)
            ids = pl.tile.full([1, 8], dtype=pl.INT32, value=-1)
            slot = pl.read(slot_ids, [req])
            width = pl.read(active_widths, [req])
            if slot >= 0 and slot < state_blocks and width > 0 and width <= VERIFY_ROWS:
                meta_row = pl.load(state_meta, [slot, 0], [1, STATE_META_STORAGE], [1, STATE_META_WIDTH])
                valid = pl.tile.read(meta_row, [0, STATE_VALID])
                generation = pl.tile.read(meta_row, [0, STATE_GENERATION])
                expected = pl.read(generations, [req])
                if valid == 1 and generation == expected:
                    anchor = pl.tile.read(meta_row, [0, STATE_ANCHOR])
                    committed = pl.tile.read(meta_row, [0, STATE_COMMITTED])
                    limit = pl.tile.read(meta_row, [0, STATE_LIMIT])
                    draft_count = pl.max(pl.min(pl.tile.read(meta_row, [0, STATE_DRAFT_COUNT]), width - 1), 0)
                    old_tokens = pl.load(state_tokens, [slot, 0], [1, STATE_TOKEN_STORAGE], [1, STATE_TOKEN_WIDTH])
                    matched = pl.cast(0, pl.INT32)
                    still_matching = pl.cast(1, pl.INT32)
                    for offset in pl.range(DRAFT_QUERY_ROWS):
                        if offset < draft_count and still_matching == 1:
                            target_tok = pl.read(target_sampled_ids, [req * VERIFY_ROWS + offset, 0])
                            decision_flag = pl.read(target_sampled_ids, [req * VERIFY_ROWS + offset, 1])
                            draft_tok = pl.cast(pl.tile.read(old_tokens, [0, offset + 1]), pl.INT32)
                            accepted_step = (decision_flag > 0) or (
                                decision_flag == 0 and target_tok == draft_tok
                            )
                            if accepted_step and anchor + offset + 1 < limit:
                                matched = pl.cast(offset + 1, pl.INT32)
                            else:
                                still_matching = pl.cast(0, pl.INT32)
                    accepted = pl.cast(matched + 1, pl.INT32)
                    next_token = pl.cast(pl.read(target_sampled_ids, [req * VERIFY_ROWS + matched, 0]), pl.INT64)
                    for offset in pl.range(matched):
                        pl.tile.write(ids, [0, offset], pl.cast(pl.tile.read(old_tokens, [0, offset + 1]), pl.INT32))
                    pl.tile.write(ids, [0, matched], pl.cast(next_token, pl.INT32))

                    # Shift newest-first Engram token history and advance anchor/committed in one aligned store.
                    new_hist = pl.tile.create([1, 8], pl.INT32)
                    for hist_idx in pl.unroll(STATE_ENGRAM_HISTORY_WIDTH):
                        if matched >= hist_idx:
                            ht = pl.cast(pl.tile.read(old_tokens, [0, matched - hist_idx]), pl.INT32)
                        else:
                            ht = pl.tile.read(meta_row, [0, STATE_ENGRAM_HISTORY_START + hist_idx - matched - 1])
                        pl.tile.write(new_hist, [0, hist_idx], ht)
                    for hist_idx in pl.unroll(STATE_ENGRAM_HISTORY_WIDTH):
                        pl.tile.write(
                            meta_row,
                            [0, STATE_ENGRAM_HISTORY_START + hist_idx],
                            pl.tile.read(new_hist, [0, hist_idx]),
                        )
                    pl.tile.write(meta_row, [0, STATE_ANCHOR], pl.cast(anchor + accepted, pl.INT32))
                    pl.tile.write(meta_row, [0, STATE_COMMITTED], pl.cast(committed + accepted, pl.INT32))
                    pl.tile.write(meta_row, [0, STATE_DRAFT_COUNT], pl.cast(0, pl.INT32))
                    pl.store(pl.set_validshape(meta_row, 1, STATE_META_WIDTH), [slot, 0], state_meta)
                    pl.tile.write(old_tokens, [0, 0], next_token)
                    pl.store(pl.set_validshape(old_tokens, 1, STATE_TOKEN_WIDTH), [slot, 0], state_tokens)

                    # Stage context publication slots and RoPE rows only for the accepted prefix.
                    slot_base = slot * DRAFT_SLOT_STRIDE
                    ctx_base = req * VERIFY_ROWS
                    for offset in pl.range(accepted):
                        pos = anchor + offset
                        if pos >= 0 and pos < rope_rows:
                            ring_row = ((pos // BLOCK_SIZE) % DRAFT_CONTEXT_PAGES) * BLOCK_SIZE + pos % BLOCK_SIZE
                            cs_elem = pl.tile.create([1, 4], pl.INT64)
                            pl.tile.write(cs_elem, [0, 0], pl.cast(slot_base + ring_row, pl.INT64))
                            pl.store(pl.set_validshape(cs_elem, 1, 1), [0, ctx_base + offset], flat_ctx_slots)
                            cos_row = pl.load(freqs_cos, [0, pos, 0], [1, 1, ROPE_HALF])
                            sin_row = pl.load(freqs_sin, [0, pos, 0], [1, 1, ROPE_HALF])
                            pl.store(pl.reshape(cos_row, [1, ROPE_HALF]), [ctx_base + offset, 0], ctx_rope_cos)
                            pl.store(pl.reshape(sin_row, [1, ROPE_HALF]), [ctx_base + offset, 0], ctx_rope_sin)
            pl.store(pl.set_validshape(ids, 1, VERIFY_ROWS), [req, 0], accepted_ids)
            ac_elem = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(ac_elem, [0, 0], accepted)
            pl.store(pl.set_validshape(ac_elem, 1, 1), [0, req], flat_counts)
            ls_elem = pl.tile.create([1, 4], pl.INT64)
            pl.tile.write(ls_elem, [0, 0], next_token)
            pl.store(pl.set_validshape(ls_elem, 1, 1), [0, req], flat_last)
    return accepted_counts


@pl.jit.inline
def publish_context_layered(
    source: pl.Tensor,
    slots: pl.Tensor,
    cache_flat: pl.Tensor[[DRAFT_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16],
    layer_offset: pl.Scalar[pl.INDEX],
    count: pl.Scalar[pl.INT32],
):
    """Publish KV rows into a flat slot-major multi-layer draft_cache using layer_offset."""
    workers = pl.max(1, pl.min(count, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="a3_dspark_publish_layered"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, count, workers):
            slot = pl.read(slots, [row])
            if slot >= 0:
                target = pl.cast(slot, pl.INDEX) + layer_offset
                cache_flat[target : target + 1, :] = source[row : row + 1, :]
    return cache_flat


@pl.jit.inline(auto_scope=False)
def draft_attention_layered(
    query: pl.Tensor,
    kv: pl.Tensor,
    slots: pl.Tensor,
    indices: pl.Tensor,
    sink: pl.Tensor,
    cache_flat: pl.Tensor[[DRAFT_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16],
    output: pl.Tensor,
    layer_offset: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
):
    """Run noncausal multi-request drafter attention over a flat slot-major draft_cache."""
    publish_context_layered(kv, slots, cache_flat, layer_offset, active)
    rows = pl.tensor.dim(query, 0)
    selected = pl.create_tensor([rows * DRAFT_ATTENTION_INDICES, HEAD_DIM], dtype=pl.BF16)
    tiles = active * (DRAFT_ATTENTION_INDICES // 16)
    workers = pl.max(1, pl.min(tiles, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="a3_dspark_gather_layered") as gathered:
        worker = pl.tile.get_block_idx()
        for tile in pl.range(worker, tiles, workers):
            row = tile // (DRAFT_ATTENTION_INDICES // 16)
            column = tile % (DRAFT_ATTENTION_INDICES // 16) * 16
            values = pl.full([16, HEAD_DIM], dtype=pl.BF16, value=0.0)
            for lane in pl.range(16):
                slot = pl.read(indices, [row, column + lane])
                if slot >= 0:
                    target = pl.cast(slot, pl.INDEX) + layer_offset
                    value = cache_flat[target : target + 1, :]
                    values = pl.assemble(values, value, [lane, 0])
            selected[row * DRAFT_ATTENTION_INDICES + column : row * DRAFT_ATTENTION_INDICES + column + 16, :] = values
    qflat = pl.reshape(query, [rows * DRAFT_LOCAL_H, HEAD_DIM])
    oflat = pl.reshape(output, [rows * DRAFT_LOCAL_H, HEAD_DIM])
    sinks = pl.reshape(sink, [1, DRAFT_LOCAL_H])
    tasks = active * (DRAFT_LOCAL_H // DRAFT_HEAD_TILE)
    core_count = pl.max(1, pl.min(tasks, pl.system.available_cluster_count()))
    with pl.spmd(core_count, name_hint="a3_dspark_attn_layered", deps=[gathered]):
        worker = pl.tile.get_block_idx()
        for task in pl.range(worker, tasks, core_count):
            row = task // (DRAFT_LOCAL_H // DRAFT_HEAD_TILE)
            head = task % (DRAFT_LOCAL_H // DRAFT_HEAD_TILE) * DRAFT_HEAD_TILE
            attention_tile(
                qflat,
                selected,
                indices,
                sinks,
                oflat,
                row * DRAFT_LOCAL_H + head,
                row * DRAFT_ATTENTION_INDICES,
                row,
                head,
                DRAFT_HEAD_TILE,
                DRAFT_ATTENTION_INDICES,
                DRAFT_KEY_TILE,
                False,
            )
    return output


@pl.jit(auto_scope=False)
def l2_validate_decode_metadata(
    slot_ids: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    generations: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    can_speculate: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    seed_payload: pl.Tensor[[DSPARK_MAX_REQS, SEED_PAYLOAD_WIDTH], pl.INT64],
    draft_ids: pl.Tensor[[DSPARK_MAX_REQS, DRAFT_QUERY_ROWS], pl.INT32],
    target_sampled_ids: pl.Tensor[[TARGET_CAPACITY, 8], pl.INT32],
    generations_step2: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    can_speculate_step2: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    seed_payload_step2: pl.Tensor[[DSPARK_MAX_REQS, SEED_PAYLOAD_WIDTH], pl.INT64],
    draft_ids_step2: pl.Tensor[[DSPARK_MAX_REQS, DRAFT_QUERY_ROWS], pl.INT32],
    target_sampled_ids_step2: pl.Tensor[[TARGET_CAPACITY, 8], pl.INT32],
    embedding: pl.Tensor[[16, D], pl.BF16],
    freqs_cos: pl.Tensor[[2, 256, ROPE_HALF], pl.FP32],
    freqs_sin: pl.Tensor[[2, 256, ROPE_HALF], pl.FP32],
    window_table: pl.Tensor[[DSPARK_MAX_REQS, 2], pl.INT32],
    window_ring_lens: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    c2a_table: pl.Tensor[[DSPARK_MAX_REQS, 2], pl.INT32],
    c1a_table: pl.Tensor[[DSPARK_MAX_REQS, 2], pl.INT32],
    state_tokens: pl.InOut[pl.Tensor[[4, STATE_TOKEN_STORAGE], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[4, STATE_META_STORAGE], pl.INT32]],
    window_cache: pl.InOut[pl.Tensor[[N_LAYERS * 2, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8]],
    window_scales: pl.InOut[pl.Tensor[[N_LAYERS * 2, BLOCK_SIZE, 1, HEAD_DIM // 32], pl.BF16]],
    compressed_cache: pl.InOut[pl.Tensor[[KV_SOURCE_COUNT * 2, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8]],
    compressed_scales: pl.InOut[pl.Tensor[[KV_SOURCE_COUNT * 2, BLOCK_SIZE, 1, HEAD_DIM // 16], pl.BF16]],
    index_cache: pl.InOut[pl.Tensor[[KV_SOURCE_COUNT * 3, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8]],
    index_scales: pl.InOut[pl.Tensor[[KV_SOURCE_COUNT * 3, BLOCK_SIZE, 1, INDEX_DIM // 32], pl.UINT8]],
    proposal_active: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT32]],
    anchor_tokens: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT32]],
    draft_slots: pl.Out[pl.Tensor[[DRAFT_CAPACITY], pl.INT64]],
    draft_indices: pl.Out[pl.Tensor[[DRAFT_CAPACITY, DRAFT_ATTENTION_INDICES], pl.INT32]],
    active_widths: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT32]],
    position_ids: pl.Out[pl.Tensor[[TARGET_CAPACITY], pl.INT32]],
    accepted_ids_step1: pl.Out[pl.Tensor[[DSPARK_MAX_REQS, VERIFY_ROWS], pl.INT32]],
    accepted_counts_step1: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT32]],
    last_sampled_step1: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT64]],
    ctx_slots_step1: pl.Out[pl.Tensor[[TARGET_CAPACITY], pl.INT64]],
    ctx_cos_step1: pl.Out[pl.Tensor[[TARGET_CAPACITY, ROPE_HALF], pl.FP32]],
    accepted_ids: pl.Out[pl.Tensor[[DSPARK_MAX_REQS, VERIFY_ROWS], pl.INT32]],
    accepted_counts: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT32]],
    last_sampled: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT64]],
    ctx_slots: pl.Out[pl.Tensor[[TARGET_CAPACITY], pl.INT64]],
    ctx_cos: pl.Out[pl.Tensor[[TARGET_CAPACITY, ROPE_HALF], pl.FP32]],
):
    """Exercise two-step DSpark metadata: page-crossing partial accept, full accept, and slot reuse."""
    draft_x_hc = pl.create_tensor([DRAFT_CAPACITY, HC_MULT, D], dtype=pl.FP32)
    draft_pre_mix = pl.create_tensor([DRAFT_CAPACITY, HC_MULT], dtype=pl.FP32)
    draft_rope_cos = pl.create_tensor([DRAFT_CAPACITY, ROPE_HALF], dtype=pl.FP32)
    draft_rope_sin = pl.create_tensor([DRAFT_CAPACITY, ROPE_HALF], dtype=pl.FP32)
    state_block_table = pl.create_tensor([DSPARK_MAX_REQS, 1], dtype=pl.INT32)
    target_x_hc = pl.create_tensor([TARGET_CAPACITY, HC_MULT, D], dtype=pl.FP32)
    target_pre_mix = pl.create_tensor([TARGET_CAPACITY, HC_MULT], dtype=pl.FP32)
    token_to_req = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT32)
    window_slots = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    window_indices = pl.create_tensor([TARGET_CAPACITY, WINDOW], dtype=pl.INT32)
    c2a_slots = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    c1a_slots = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    query_start_loc = pl.create_tensor([DSPARK_MAX_REQS + 1], dtype=pl.INT32)
    tap_rows = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT32)
    ctx_sin = pl.create_tensor([TARGET_CAPACITY, ROPE_HALF], dtype=pl.FP32)

    # Step 1: seed slot 0 at anchor=125 (crossing the 128-token page boundary) with cmp_blocks != idx_blocks.
    dspark_apply_seeds(
        slot_ids, seed_payload, state_tokens, state_meta,
        window_cache, window_scales, compressed_cache, compressed_scales,
        index_cache, index_scales,
    )
    dspark_prepare_propose(
        slot_ids, generations, can_speculate, state_tokens, state_meta,
        freqs_cos, freqs_sin, embedding,
        draft_x_hc, draft_pre_mix, draft_rope_cos, draft_rope_sin,
        draft_slots, draft_indices, proposal_active, anchor_tokens,
        pl.cast(2 * DRAFT_QUERY_ROWS, pl.INT32),
        noise_token_id=7,
    )
    decode_prepare_verify(
        slot_ids, generations, proposal_active, draft_ids, state_tokens, state_meta,
        embedding, window_table, window_ring_lens, c2a_table, c1a_table,
        active_widths, state_block_table, target_x_hc, target_pre_mix,
        position_ids, token_to_req, window_slots, window_indices,
        c2a_slots, c1a_slots, query_start_loc, tap_rows,
        pl.cast(2 * VERIFY_ROWS, pl.INT32),
    )
    decode_accept_greedy(
        slot_ids, generations, active_widths, target_sampled_ids,
        state_tokens, state_meta, freqs_cos, freqs_sin,
        accepted_ids_step1, accepted_counts_step1, last_sampled_step1,
        ctx_slots_step1, ctx_cos_step1, ctx_sin,
    )

    # Step 2: continue slot 0 from page 1 (anchor=129) to full acceptance while reusing slot 1 at gen=3.
    dspark_apply_seeds(
        slot_ids, seed_payload_step2, state_tokens, state_meta,
        window_cache, window_scales, compressed_cache, compressed_scales,
        index_cache, index_scales,
    )
    dspark_prepare_propose(
        slot_ids, generations_step2, can_speculate_step2, state_tokens, state_meta,
        freqs_cos, freqs_sin, embedding,
        draft_x_hc, draft_pre_mix, draft_rope_cos, draft_rope_sin,
        draft_slots, draft_indices, proposal_active, anchor_tokens,
        pl.cast(2 * DRAFT_QUERY_ROWS, pl.INT32),
        noise_token_id=7,
    )
    decode_prepare_verify(
        slot_ids, generations_step2, proposal_active, draft_ids_step2, state_tokens, state_meta,
        embedding, window_table, window_ring_lens, c2a_table, c1a_table,
        active_widths, state_block_table, target_x_hc, target_pre_mix,
        position_ids, token_to_req, window_slots, window_indices,
        c2a_slots, c1a_slots, query_start_loc, tap_rows,
        pl.cast(2 * VERIFY_ROWS, pl.INT32),
    )
    decode_accept_greedy(
        slot_ids, generations_step2, active_widths, target_sampled_ids_step2,
        state_tokens, state_meta, freqs_cos, freqs_sin,
        accepted_ids, accepted_counts, last_sampled,
        ctx_slots, ctx_cos, ctx_sin,
    )
    return None


def golden_decode_metadata(tensors):
    """Reference outputs for two-step seed reset, propose, verify metadata, and greedy accept."""
    import torch

    def _ring_row(slot_id: int, pos: int) -> int:
        return slot_id * DRAFT_SLOT_STRIDE + ((pos // BLOCK_SIZE) % DRAFT_CONTEXT_PAGES) * BLOCK_SIZE + pos % BLOCK_SIZE

    # Step 1 seed reset on slot 0: window block=1 first=125, c2a block=1 first=62, c1a block=2 first=125.
    for layer in range(N_LAYERS):
        tensors["window_cache"][layer * 2 + 1, 125:, :, :] = 0
        tensors["window_scales"][layer * 2 + 1, 125:, :, :] = 0
    for src in range(KV_SOURCE_COUNT):
        blk = 1 if src < C2A_SOURCE_COUNT else 2
        first = 62 if src < C2A_SOURCE_COUNT else 125
        if blk < 2:
            tensors["compressed_cache"][src * 2 + blk, first:, :, :] = 0
            tensors["compressed_scales"][src * 2 + blk, first:, :, :] = 0
        if blk < 3:
            tensors["index_cache"][src * 3 + blk, first:, :, :] = 0
            tensors["index_scales"][src * 3 + blk, first:, :, :] = 127

    # Step 1 greedy accept: req 0 matches drafts 4, 5, 6 then diverges with 9 (4 tokens, 125 -> 129);
    # req 1 samples 12 (1 token, 20 -> 21).
    tensors["accepted_ids_step1"].fill_(-1)
    tensors["accepted_counts_step1"].zero_()
    tensors["last_sampled_step1"].zero_()
    tensors["accepted_ids_step1"][0, :4] = torch.tensor([4, 5, 6, 9], dtype=torch.int32)
    tensors["accepted_counts_step1"][0] = 4
    tensors["last_sampled_step1"][0] = 9
    tensors["accepted_ids_step1"][1, 0] = 12
    tensors["accepted_counts_step1"][1] = 1
    tensors["last_sampled_step1"][1] = 12
    tensors["ctx_slots_step1"].fill_(-1)
    tensors["ctx_cos_step1"].zero_()
    for offset in range(4):
        pos = 125 + offset
        tensors["ctx_slots_step1"][offset] = _ring_row(0, pos)
        tensors["ctx_cos_step1"][offset] = tensors["freqs_cos"][0, pos]
    tensors["ctx_slots_step1"][VERIFY_ROWS] = _ring_row(1, 20)
    tensors["ctx_cos_step1"][VERIFY_ROWS] = tensors["freqs_cos"][0, 20]

    # Step 2 propose: req 0 (slot 0, anchor=129, tok=9) and reused req 1 (slot 1, gen=3, anchor=40, tok=11).
    tensors["proposal_active"].zero_()
    tensors["proposal_active"][0] = 1
    tensors["proposal_active"][1] = 1
    tensors["anchor_tokens"].zero_()
    tensors["anchor_tokens"][0] = 9
    tensors["anchor_tokens"][1] = 11
    tensors["draft_slots"].fill_(-1)
    tensors["draft_indices"].fill_(-1)
    for req_id, slot_id, anchor_pos in ((0, 0, 129), (1, 1, 40)):
        base = req_id * DRAFT_QUERY_ROWS
        first = max(0, anchor_pos - DRAFT_CONTEXT_ROWS)
        total_keys = anchor_pos + DRAFT_QUERY_ROWS - first
        idx_row = torch.full((DRAFT_ATTENTION_INDICES,), -1, dtype=torch.int32)
        for k in range(total_keys):
            idx_row[k] = _ring_row(slot_id, first + k)
        for q in range(DRAFT_QUERY_ROWS):
            tensors["draft_slots"][base + q] = _ring_row(slot_id, anchor_pos + q)
            tensors["draft_indices"][base + q] = idx_row

    # Step 2 verify: both req 0 (129..134) and req 1 (40..45) verify 6 rows.
    tensors["active_widths"].zero_()
    tensors["active_widths"][0] = VERIFY_ROWS
    tensors["active_widths"][1] = VERIFY_ROWS
    tensors["position_ids"].fill_(-1)
    for o in range(VERIFY_ROWS):
        tensors["position_ids"][o] = 129 + o
        tensors["position_ids"][VERIFY_ROWS + o] = 40 + o

    # Step 2 greedy accept: req 0 full accept (5 drafts [10..14] + bonus 15 -> 6 tokens, 129 -> 135);
    # req 1 partial accept (1 draft [2] + bonus 13 -> 2 tokens, 40 -> 42).
    tensors["accepted_ids"].fill_(-1)
    tensors["accepted_counts"].zero_()
    tensors["last_sampled"].zero_()
    tensors["accepted_ids"][0, :6] = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32)
    tensors["accepted_counts"][0] = 6
    tensors["last_sampled"][0] = 15
    tensors["accepted_ids"][1, :2] = torch.tensor([2, 13], dtype=torch.int32)
    tensors["accepted_counts"][1] = 2
    tensors["last_sampled"][1] = 13
    tensors["ctx_slots"].fill_(-1)
    tensors["ctx_cos"].zero_()
    for offset in range(6):
        pos = 129 + offset
        tensors["ctx_slots"][offset] = _ring_row(0, pos)
        tensors["ctx_cos"][offset] = tensors["freqs_cos"][0, pos]
    for offset in range(2):
        pos = 40 + offset
        tensors["ctx_slots"][VERIFY_ROWS + offset] = _ring_row(1, pos)
        tensors["ctx_cos"][VERIFY_ROWS + offset] = tensors["freqs_cos"][0, pos]

    # Final post-step-2 persistent state_tokens & state_meta.
    tensors["state_tokens"][0, 0] = 15
    tensors["state_tokens"][0, 1:6] = torch.tensor([10, 11, 12, 13, 14], dtype=torch.int64)
    tensors["state_meta"][0, :STATE_META_WIDTH] = torch.tensor(
        [1, 1, 135, 135, 0, 256, 14, 13, 12], dtype=torch.int32
    )
    tensors["state_tokens"][1, 0] = 13
    tensors["state_tokens"][1, 1:6] = torch.tensor([2, 3, 4, 5, 6], dtype=torch.int64)
    tensors["state_meta"][1, :STATE_META_WIDTH] = torch.tensor(
        [1, 3, 42, 42, 0, 256, 2, 11, 7], dtype=torch.int32
    )


if __name__ == "__main__":
    import argparse

    import torch
    from golden import TensorSpec, ratio_allclose, run

    parser = argparse.ArgumentParser(description="Validate A3 DSpark device metadata helpers.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()

    slot_ids = torch.full((DSPARK_MAX_REQS,), -1, dtype=torch.int32)
    slot_ids[0] = 0
    slot_ids[1] = 1
    generations = torch.zeros((DSPARK_MAX_REQS,), dtype=torch.int32)
    generations[0] = 1
    generations[1] = 2
    can_speculate = torch.zeros((DSPARK_MAX_REQS,), dtype=torch.int32)
    can_speculate[0] = 1
    seed_payload = torch.zeros((DSPARK_MAX_REQS, SEED_PAYLOAD_WIDTH), dtype=torch.int64)
    seed_payload[0, :14] = torch.tensor([1, 3, 1, 125, 256, 1, 2, 3, 1, 125, 1, 62, 2, 125], dtype=torch.int64)
    draft_ids = torch.zeros((DSPARK_MAX_REQS, DRAFT_QUERY_ROWS), dtype=torch.int32)
    draft_ids[0] = torch.tensor([4, 5, 6, 7, 8], dtype=torch.int32)
    target_sampled_ids = torch.zeros((TARGET_CAPACITY, 8), dtype=torch.int32)
    target_sampled_ids[0, 0] = 4
    target_sampled_ids[1, 0] = 5
    target_sampled_ids[2, 0] = 6
    target_sampled_ids[3, 0] = 9
    target_sampled_ids[VERIFY_ROWS, 0] = 12

    generations_step2 = torch.zeros((DSPARK_MAX_REQS,), dtype=torch.int32)
    generations_step2[0] = 1
    generations_step2[1] = 3
    can_speculate_step2 = torch.zeros((DSPARK_MAX_REQS,), dtype=torch.int32)
    can_speculate_step2[0] = 1
    can_speculate_step2[1] = 1
    seed_payload_step2 = torch.zeros((DSPARK_MAX_REQS, SEED_PAYLOAD_WIDTH), dtype=torch.int64)
    seed_payload_step2[1, :14] = torch.tensor([1, 11, 3, 40, 256, 7, 8, 9, -1, 0, -1, 0, -1, 0], dtype=torch.int64)
    draft_ids_step2 = torch.zeros((DSPARK_MAX_REQS, DRAFT_QUERY_ROWS), dtype=torch.int32)
    draft_ids_step2[0] = torch.tensor([10, 11, 12, 13, 14], dtype=torch.int32)
    draft_ids_step2[1] = torch.tensor([2, 3, 4, 5, 6], dtype=torch.int32)
    target_sampled_ids_step2 = torch.zeros((TARGET_CAPACITY, 8), dtype=torch.int32)
    for idx, tok in enumerate((10, 11, 12, 13, 14, 15)):
        target_sampled_ids_step2[idx, 0] = tok
    target_sampled_ids_step2[VERIFY_ROWS + 0, 0] = 2
    target_sampled_ids_step2[VERIFY_ROWS + 1, 0] = 13

    freqs_cos = torch.zeros((2, 256, ROPE_HALF), dtype=torch.float32)
    freqs_sin = torch.zeros((2, 256, ROPE_HALF), dtype=torch.float32)
    pos_vals = (torch.arange(1, 257, dtype=torch.float32) * 0.25).unsqueeze(-1)
    freqs_cos[0] = pos_vals.expand(256, ROPE_HALF)
    freqs_sin[0] = -pos_vals.expand(256, ROPE_HALF)

    state_tokens = torch.zeros((4, STATE_TOKEN_STORAGE), dtype=torch.int64)
    state_tokens[1, 0] = 5
    state_meta = torch.zeros((4, STATE_META_STORAGE), dtype=torch.int32)
    state_meta[1, :STATE_META_WIDTH] = torch.tensor([1, 2, 20, 20, 0, 256, 8, 9, 10], dtype=torch.int32)
    window_table = torch.zeros((DSPARK_MAX_REQS, 2), dtype=torch.int32)
    window_ring_lens = torch.full((DSPARK_MAX_REQS,), 2, dtype=torch.int32)
    c2a_table = torch.zeros((DSPARK_MAX_REQS, 2), dtype=torch.int32)
    c1a_table = torch.zeros((DSPARK_MAX_REQS, 2), dtype=torch.int32)

    specs = [
        TensorSpec("slot_ids", list(slot_ids.shape), slot_ids.dtype, init_value=slot_ids),
        TensorSpec("generations", list(generations.shape), generations.dtype, init_value=generations),
        TensorSpec("can_speculate", list(can_speculate.shape), can_speculate.dtype, init_value=can_speculate),
        TensorSpec("seed_payload", list(seed_payload.shape), seed_payload.dtype, init_value=seed_payload),
        TensorSpec("draft_ids", list(draft_ids.shape), draft_ids.dtype, init_value=draft_ids),
        TensorSpec("target_sampled_ids", list(target_sampled_ids.shape), target_sampled_ids.dtype, init_value=target_sampled_ids),
        TensorSpec("generations_step2", list(generations_step2.shape), generations_step2.dtype, init_value=generations_step2),
        TensorSpec("can_speculate_step2", list(can_speculate_step2.shape), can_speculate_step2.dtype, init_value=can_speculate_step2),
        TensorSpec("seed_payload_step2", list(seed_payload_step2.shape), seed_payload_step2.dtype, init_value=seed_payload_step2),
        TensorSpec("draft_ids_step2", list(draft_ids_step2.shape), draft_ids_step2.dtype, init_value=draft_ids_step2),
        TensorSpec("target_sampled_ids_step2", list(target_sampled_ids_step2.shape), target_sampled_ids_step2.dtype, init_value=target_sampled_ids_step2),
        TensorSpec("embedding", [16, D], torch.bfloat16, init_value=lambda: torch.ones((16, D), dtype=torch.bfloat16)),
        TensorSpec("freqs_cos", list(freqs_cos.shape), freqs_cos.dtype, init_value=freqs_cos),
        TensorSpec("freqs_sin", list(freqs_sin.shape), freqs_sin.dtype, init_value=freqs_sin),
        TensorSpec("window_table", list(window_table.shape), window_table.dtype, init_value=window_table),
        TensorSpec("window_ring_lens", list(window_ring_lens.shape), window_ring_lens.dtype, init_value=window_ring_lens),
        TensorSpec("c2a_table", list(c2a_table.shape), c2a_table.dtype, init_value=c2a_table),
        TensorSpec("c1a_table", list(c1a_table.shape), c1a_table.dtype, init_value=c1a_table),
        TensorSpec("state_tokens", list(state_tokens.shape), state_tokens.dtype, init_value=state_tokens),
        TensorSpec("state_meta", list(state_meta.shape), state_meta.dtype, init_value=state_meta),
        TensorSpec("window_cache", [N_LAYERS * 2, BLOCK_SIZE, 1, HEAD_DIM], torch.uint8,
                   init_value=lambda: torch.full((N_LAYERS * 2, BLOCK_SIZE, 1, HEAD_DIM), 7, dtype=torch.uint8)),
        TensorSpec("window_scales", [N_LAYERS * 2, BLOCK_SIZE, 1, HEAD_DIM // 32], torch.bfloat16,
                   init_value=lambda: torch.ones((N_LAYERS * 2, BLOCK_SIZE, 1, HEAD_DIM // 32), dtype=torch.bfloat16)),
        TensorSpec("compressed_cache", [KV_SOURCE_COUNT * 2, BLOCK_SIZE, 1, HEAD_DIM // 2], torch.uint8,
                   init_value=lambda: torch.full((KV_SOURCE_COUNT * 2, BLOCK_SIZE, 1, HEAD_DIM // 2), 9, dtype=torch.uint8)),
        TensorSpec("compressed_scales", [KV_SOURCE_COUNT * 2, BLOCK_SIZE, 1, HEAD_DIM // 16], torch.bfloat16,
                   init_value=lambda: torch.ones((KV_SOURCE_COUNT * 2, BLOCK_SIZE, 1, HEAD_DIM // 16), dtype=torch.bfloat16)),
        TensorSpec("index_cache", [KV_SOURCE_COUNT * 3, BLOCK_SIZE, 1, INDEX_DIM // 2], torch.uint8,
                   init_value=lambda: torch.full((KV_SOURCE_COUNT * 3, BLOCK_SIZE, 1, INDEX_DIM // 2), 5, dtype=torch.uint8)),
        TensorSpec("index_scales", [KV_SOURCE_COUNT * 3, BLOCK_SIZE, 1, INDEX_DIM // 32], torch.uint8,
                   init_value=lambda: torch.full((KV_SOURCE_COUNT * 3, BLOCK_SIZE, 1, INDEX_DIM // 32), 3, dtype=torch.uint8)),
        TensorSpec("proposal_active", [DSPARK_MAX_REQS], torch.int32),
        TensorSpec("anchor_tokens", [DSPARK_MAX_REQS], torch.int32),
        TensorSpec("draft_slots", [DRAFT_CAPACITY], torch.int64),
        TensorSpec("draft_indices", [DRAFT_CAPACITY, DRAFT_ATTENTION_INDICES], torch.int32),
        TensorSpec("active_widths", [DSPARK_MAX_REQS], torch.int32),
        TensorSpec("position_ids", [TARGET_CAPACITY], torch.int32),
        TensorSpec("accepted_ids_step1", [DSPARK_MAX_REQS, VERIFY_ROWS], torch.int32),
        TensorSpec("accepted_counts_step1", [DSPARK_MAX_REQS], torch.int32),
        TensorSpec("last_sampled_step1", [DSPARK_MAX_REQS], torch.int64),
        TensorSpec("ctx_slots_step1", [TARGET_CAPACITY], torch.int64),
        TensorSpec("ctx_cos_step1", [TARGET_CAPACITY, ROPE_HALF], torch.float32),
        TensorSpec("accepted_ids", [DSPARK_MAX_REQS, VERIFY_ROWS], torch.int32),
        TensorSpec("accepted_counts", [DSPARK_MAX_REQS], torch.int32),
        TensorSpec("last_sampled", [DSPARK_MAX_REQS], torch.int64),
        TensorSpec("ctx_slots", [TARGET_CAPACITY], torch.int64),
        TensorSpec("ctx_cos", [TARGET_CAPACITY, ROPE_HALF], torch.float32),
    ]
    exact = ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0)
    compare = {
        name: exact for name in (
            "state_tokens", "state_meta", "window_cache", "window_scales",
            "compressed_cache", "compressed_scales", "index_cache", "index_scales",
            "proposal_active", "anchor_tokens", "draft_slots", "draft_indices",
            "active_widths", "position_ids",
            "accepted_ids_step1", "accepted_counts_step1", "last_sampled_step1",
            "ctx_slots_step1", "ctx_cos_step1",
            "accepted_ids", "accepted_counts", "last_sampled", "ctx_slots", "ctx_cos",
        )
    }
    result = run(
        fn=l2_validate_decode_metadata,
        specs=specs,
        golden_fn=golden_decode_metadata,
        config={"backend_type": args.backend_type, "execution_mode": args.execution_mode, "device_id": args.device},
        compare_fn=compare,
        compile_only=args.compile_only,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
