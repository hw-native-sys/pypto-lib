# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
"""Build V4.1 DSpark context KV and run draft queries."""

import argparse

import pypto.language as pl
import pypto.language.distributed as pld
import torch

import config as C
from config import (
    BLOCK_SIZE, B_DYN, DECODE_BATCH, EP_SIZE, FLASH, MOE_TOKENS, TABLE_DYN, WINDOW_CACHE_BYTES,
    DSPARK_DRAFT_LAYERS, DSPARK_N_ROUTED_EXPERTS, DSPARK_NUM_EXPERTS_PER_TOK,
    DSPARK_NOISE_TOKEN_ID, DSPARK_QUERY_WIDTH, DSPARK_SWA_INDEX_WIDTH,
)
from decode_metadata import (
    DRAFT_TOKEN, REJECTION_STATE_META_WIDTH, ROPE_ROWS_DYN, STATE_ANCHOR, STATE_DRAFT_COUNT, STATE_GENERATION,
    STATE_LIMIT, STATE_SLOTS_DYN, STATE_TOKEN_WIDTH, STATE_VALID,
)
from mega_moe import (
    FP4_PANEL_ROWS, MX_PACKED_LANE_COLS, MX_W1_PACKED_ROWS, MX_W2_PACKED_ROWS, MX_W3_PACKED_ROWS,
    megamoe, use_packed_decode_weights, workspace_layout,
)
from input_pack import pack_x_hc
from decode_moe import (
    BALANCED_ROUTING, FFN_NO_REPLICA_TABLE, NATIVE_EPLB_DECODE, REQUESTED_DRAFT_LOGICAL_EXPERTS,
    decode_ffn_kernel, initialize_balanced_routes, resolve_logical_experts,
    route_decode_megamoe, route_decode_megamoe_eplb, validate_eplb_tables,
)

from gate import MEGA_GATE_MAX_SPLITS
from hc import FIXED_HC_ROW_LIMIT, hc_post, mega_mhc, hc_pre, mega_mhc_moe
from qkv_proj_rope import NATIVE_WEIGHT_BYTES
from dspark_attn import dspark_attn, l3_dspark_prefill_context_kv
from utils import forward_replay_weight_shapes


_shape_parser = argparse.ArgumentParser(add_help=False)
_shape_parser.add_argument("--draft-weight-bank-size", type=int, choices=(1, DSPARK_DRAFT_LAYERS))
_shape_parser.add_argument("--draft-experts-per-rank", type=int, default=DSPARK_N_ROUTED_EXPERTS // EP_SIZE)
_shape_parser.add_argument("--packed-routed-weights", action=argparse.BooleanOptionalAction)
_shape_parser.add_argument("--runtime-dir", default=None)
_shape_options = _shape_parser.parse_known_args()[0]
_default_bank_size = DSPARK_DRAFT_LAYERS
_default_packed = False
if _shape_options.runtime_dir and (
    _shape_options.draft_weight_bank_size is None or _shape_options.packed_routed_weights is None
):
    _replay_shapes = forward_replay_weight_shapes(_shape_options.runtime_dir)
    _draft_prefix = "draft_" if "draft_main_proj_weight" in _replay_shapes else ""
    _replay_qkv = _replay_shapes.get(_draft_prefix + "wqkv")
    _replay_routed_w1 = _replay_shapes.get(_draft_prefix + "routed_w1")
    if _replay_qkv is not None:
        _default_bank_size = _replay_qkv[1]
    if _replay_routed_w1 is not None:
        _default_packed = _replay_routed_w1[-1] == FP4_PANEL_ROWS * MX_PACKED_LANE_COLS
if (
    _shape_options.draft_experts_per_rank <= 0
    or not DSPARK_NUM_EXPERTS_PER_TOK <= EP_SIZE * _shape_options.draft_experts_per_rank <= 1024
):
    _shape_parser.error("--draft-experts-per-rank must give between draft TopK and 1024 routed physical slots")


# model config
D = FLASH.hidden_size
HC_MULT = FLASH.hc_mult
HC_DIM = FLASH.hc_dim
MIX_HC = FLASH.mix_hc
HEAD_DIM = FLASH.head_dim
ROPE_DIM = FLASH.qk_rope_head_dim
Q_LORA = FLASH.q_lora_rank
LOCAL_H = FLASH.num_attention_heads
LOCAL_O_GROUPS = FLASH.o_groups
O_LORA = FLASH.o_lora_rank
O_GROUP_IN = FLASH.num_attention_heads * HEAD_DIM // FLASH.o_groups
LOCAL_O_WIDTH = LOCAL_O_GROUPS * O_LORA
VOCAB = FLASH.vocab_size
DRAFT_WEIGHT_BANK_SIZE = _shape_options.draft_weight_bank_size or _default_bank_size
if DRAFT_WEIGHT_BANK_SIZE not in (1, DSPARK_DRAFT_LAYERS):
    _shape_parser.error(f"draft weight bank size must be 1 or {DSPARK_DRAFT_LAYERS}")
N_LOCAL_EXPERTS = _shape_options.draft_experts_per_rank
TOPK = DSPARK_NUM_EXPERTS_PER_TOK
N_EXPERTS = resolve_logical_experts(REQUESTED_DRAFT_LOGICAL_EXPERTS, EP_SIZE * N_LOCAL_EXPERTS, TOPK)
MOE_INTER = FLASH.moe_intermediate_size
MX_GROUP = FLASH.weight_block_size[0]

DSPARK_WINDOW = FLASH.sliding_window


# Input packing tile.
PACK_X_HC_TILE = D if MOE_TOKENS >= 64 else D // 2 if MOE_TOKENS >= 32 else D // 4
MARKOV_REQUEST_TILE = (DECODE_BATCH + 63) // 64 * 64


MOE_WORKSPACE_BYTES, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET = workspace_layout(EP_SIZE, N_LOCAL_EXPERTS, MOE_TOKENS, TOPK, D, MOE_INTER)
FUSE_DRAFT_FFN = (
    NATIVE_EPLB_DECODE and N_EXPERTS <= 384 and DRAFT_TOKEN <= MOE_TOKENS <= FIXED_HC_ROW_LIMIT
    and MOE_TOKENS % 16 == 0 and TOPK == 3
)
BALANCED_SLOTS = N_LOCAL_EXPERTS if BALANCED_ROUTING else 0
_decode_draft_ffn = decode_ffn_kernel(
    "_decode_draft_ffn", MOE_TOKENS, N_EXPERTS, N_LOCAL_EXPERTS, TOPK, fixed_rows=DRAFT_TOKEN,
)

PACK_ROUTED_WEIGHTS = _default_packed
if _shape_options.packed_routed_weights is not None:
    PACK_ROUTED_WEIGHTS = _shape_options.packed_routed_weights and use_packed_decode_weights(MOE_TOKENS, N_LOCAL_EXPERTS, TOPK)
PANEL_ROWS = FP4_PANEL_ROWS if PACK_ROUTED_WEIGHTS else 1
WEIGHT_PANEL_BYTES = PANEL_ROWS * MX_PACKED_LANE_COLS
W1_DEVICE_ROWS = MX_W1_PACKED_ROWS // PANEL_ROWS
W2_DEVICE_ROWS = MX_W2_PACKED_ROWS // PANEL_ROWS
W3_DEVICE_ROWS = MX_W3_PACKED_ROWS // PANEL_ROWS


@pl.jit.inline(auto_scope=False)
def dspark_metadata(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    state_tokens: pl.Tensor[[STATE_SLOTS_DYN, STATE_TOKEN_WIDTH], pl.INT64],
    state_meta: pl.Tensor[[STATE_SLOTS_DYN, REJECTION_STATE_META_WIDTH], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, TABLE_DYN], pl.INT32],
    draft_rope_table: pl.Tensor[[ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    anchor_ids: pl.Out[pl.Tensor[[B_DYN], pl.INT64]],
    first_query_positions: pl.Out[pl.Tensor[[B_DYN], pl.INT32]],
    proposal_row_indices: pl.Out[pl.Tensor],
    markov_initial: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_offsets: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_slots: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_stopped: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT8]],
    proposal_owner: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    padded_ids: pl.Out[pl.Tensor[[MOE_TOKENS], pl.INT64]],
    padded_slots: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS], pl.INT32]],
    padded_indices: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], pl.INT32]],
    qkv_positions: pl.Out[pl.Tensor[[MOE_TOKENS], pl.INT32]],
    pre_mix: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32]],
    request_rows: pl.Scalar[pl.INDEX],
    local_batch: pl.Scalar[pl.INDEX],
):
    """Prepare proposal rows, Markov controls, sliding-window indices, RoPE, and LM-head row IDs."""
    state_tokens.bind_dynamic(0, STATE_SLOTS_DYN)
    state_meta.bind_dynamic(0, STATE_SLOTS_DYN)
    state_slots = pl.tensor.dim(state_tokens, 0)
    table_blocks = pl.tensor.dim(block_tables, 2)
    rope_rows = pl.tensor.dim(draft_rope_table, 0)
    flat_qkv_positions = pl.reshape(qkv_positions, [1, MOE_TOKENS])
    proposal_rows = pl.tensor.dim(proposal_row_indices, 0)
    request_groups = (MOE_TOKENS + DSPARK_QUERY_WIDTH - 1) // DSPARK_QUERY_WIDTH
    flat_anchor_ids = pl.reshape(anchor_ids, [1, request_rows])
    flat_first_positions = pl.reshape(first_query_positions, [1, request_rows])
    flat_proposal_rows = pl.reshape(proposal_row_indices, [1, proposal_rows])
    flat_initial = pl.reshape(markov_initial, [1, DECODE_BATCH])
    flat_offsets = pl.reshape(markov_offsets, [1, DECODE_BATCH])
    flat_write_slots = pl.reshape(markov_slots, [1, DECODE_BATCH])
    flat_stopped = pl.reshape(markov_stopped, [1, DECODE_BATCH])
    flat_owners = pl.reshape(proposal_owner, [1, DECODE_BATCH])
    flat_request_slots = pl.reshape(slot_ids, [1, DECODE_BATCH])
    flat_generations = pl.reshape(generations, [1, DECODE_BATCH])
    flat_padded_ids = pl.reshape(padded_ids, [1, MOE_TOKENS])
    flat_indices = pl.reshape(padded_indices, [DSPARK_DRAFT_LAYERS * MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH])
    layer_requests = request_groups * DSPARK_DRAFT_LAYERS
    workers = pl.min(pl.min(layer_requests, 64), pl.system.available_aiv_count())
    for core in pl.spmd(workers, name_hint="dspark_metadata"):
        stride = pl.tile.get_block_num()
        draft_tokens = local_batch * DSPARK_QUERY_WIDTH
        for start in pl.range(core * 64, proposal_rows, stride * 64):
            columns = pl.tile.arange(pl.cast(start, pl.INT32), [1, 64], dtype=pl.INT32)
            mask = pl.tile.cmps(columns, pl.cast(draft_tokens, pl.INT32), cmp_type=2)
            row_ids = pl.tile.select(mask, columns, -1)
            valid = pl.min(64, proposal_rows - start)
            pl.store(pl.set_validshape(row_ids, 1, valid), [0, start], flat_proposal_rows)

        if core == 0:
            offsets = pl.tile.full([1, (DECODE_BATCH + 7) // 8 * 8], pl.INT32, 0)
            stopped = pl.tile.full([1, (DECODE_BATCH + 31) // 32 * 32], pl.INT8, 0)
            pl.store(pl.set_validshape(offsets, 1, DECODE_BATCH), [0, 0], flat_offsets)
            pl.store(pl.set_validshape(stopped, 1, DECODE_BATCH), [0, 0], flat_stopped)

        # Reuse the same request tables for ownership and all draft layers.
        request_slots = pl.load(flat_request_slots, [0, 0], [1, MARKOV_REQUEST_TILE], [1, DECODE_BATCH], target_memory=pl.Mem.Vec)
        request_generations = pl.load(flat_generations, [0, 0], [1, MARKOV_REQUEST_TILE], [1, DECODE_BATCH], target_memory=pl.Mem.Vec)
        request_slots_full = pl.tile.fillpad(request_slots, 0)
        request_generations_full = pl.tile.fillpad(request_generations, 0)
        request_slots_vec = pl.reshape(pl.set_validshape(request_slots_full, 1, MARKOV_REQUEST_TILE), [MARKOV_REQUEST_TILE])
        request_generations_vec = pl.reshape(pl.set_validshape(request_generations_full, 1, MARKOV_REQUEST_TILE), [MARKOV_REQUEST_TILE])

        # Per-request anchor, deduplicated slot owner, and compact pool write slot.
        for req in pl.range(core, DECODE_BATCH, stride):
            mk_request_slot = pl.tile.read(request_slots, [0, req])
            mk_anchor = pl.cast(0, pl.INT64)
            mk_position = pl.cast(0, pl.INT32)
            mk_write_slot = pl.cast(0, pl.INT32)
            mk_owner = pl.cast(-1, pl.INT32)

            if req < local_batch and mk_request_slot >= 0 and mk_request_slot < state_slots:
                mk_header = pl.load(state_meta, [mk_request_slot, 0], [1, 8])
                mk_valid = pl.tile.read(mk_header, [0, STATE_VALID])
                mk_generation = pl.tile.read(mk_header, [0, STATE_GENERATION])
                mk_pos = pl.tile.read(mk_header, [0, STATE_ANCHOR])
                mk_limit = pl.tile.read(mk_header, [0, STATE_LIMIT])
                mk_count = pl.tile.read(mk_header, [0, STATE_DRAFT_COUNT])
                mk_expected = pl.tile.read(request_generations, [0, req])
                if (
                    mk_valid == 1
                    and mk_generation == mk_expected
                    and mk_pos > 0
                    and mk_pos + DSPARK_QUERY_WIDTH < mk_limit
                    and mk_pos + DSPARK_QUERY_WIDTH <= rope_rows
                ):
                    if mk_count == 0:
                        owner_tile = pl.tile.create([64], pl.INT32, pl.Mem.Vec)
                        with pl.reg_scope():
                            owner_full = pl.reg.full_mask(lanes=64)
                            owner_one = pl.reg.active_mask(1, lanes=64)
                            # The earliest live request with the current generation owns the slot.
                            owner_missing = pl.reg.broadcast(DECODE_BATCH, lanes=64, dtype=pl.INT32)
                            owner_count = pl.cast(local_batch, pl.INT32)
                            for part, (best,) in pl.hardware_loop(MARKOV_REQUEST_TILE // 64, init_values=(owner_missing,)):
                                base = part * 64
                                owner_lanes = pl.reg.index_gen(pl.cast(base, pl.INT32), lanes=64, dtype=pl.INT32)
                                owner_slots = pl.reg.load(request_slots_vec, base, lanes=64)
                                owner_gens = pl.reg.load(request_generations_vec, base, lanes=64)
                                owner_live = pl.reg.compares(owner_lanes, owner_count, owner_full, predicate="lt")
                                same_slot = pl.reg.compares(owner_slots, mk_request_slot, owner_full, predicate="eq")
                                same_gen = pl.reg.compares(owner_gens, mk_generation, owner_full, predicate="eq")
                                owner_match = pl.reg.mask_and(owner_live, pl.reg.mask_and(same_slot, same_gen))
                                candidates = pl.reg.select(owner_match, owner_lanes, owner_missing)
                                owner_candidates = pl.yield_(pl.reg.minimum(best, candidates, owner_full))
                            owner_min = pl.reg.reduce_min(owner_candidates, owner_full)
                            owner_min_vec = pl.reg.group_broadcast(owner_min, lanes=64)
                            owner_tile = pl.reg.store(owner_tile, 0, owner_min_vec, owner_one)
                        owner_index = pl.tile.read(owner_tile, [0])
                        if owner_index < DECODE_BATCH:
                            mk_owner = owner_index
                    if mk_owner == req:
                        mk_write_slot = pl.cast(req + 1, pl.INT32)
                    mk_anchor = pl.read(state_tokens, [mk_request_slot, 0])
                    mk_position = mk_pos
            owner_element = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(owner_element, [0, 0], mk_owner)
            pl.store(pl.set_validshape(owner_element, 1, 1), [0, req], flat_owners)

            if req < request_rows:
                anchor_element = pl.tile.create([1, 4], pl.INT64)
                pl.tile.write(anchor_element, [0, 0], mk_anchor)
                pl.store(pl.set_validshape(anchor_element, 1, 1), [0, req], flat_anchor_ids)
                position_element = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(position_element, [0, 0], mk_position)
                pl.store(pl.set_validshape(position_element, 1, 1), [0, req], flat_first_positions)
            initial_element = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(initial_element, [0, 0], pl.cast(mk_anchor, pl.INT32))
            pl.store(pl.set_validshape(initial_element, 1, 1), [0, req], flat_initial)
            slot_element = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(slot_element, [0, 0], mk_write_slot)
            pl.store(pl.set_validshape(slot_element, 1, 1), [0, req], flat_write_slots)
        for work in pl.range(core, layer_requests, stride):
            layer = work % DSPARK_DRAFT_LAYERS
            request = work // DSPARK_DRAFT_LAYERS
            first = pl.cast(0, pl.INT32)
            anchor_token = pl.cast(0, pl.INT64)
            if request < request_rows:
                request_slot = pl.tile.read(request_slots, [0, request])
                if request < local_batch and request_slot >= 0 and request_slot < state_slots:
                    state = pl.load(state_meta, [request_slot, 0], [1, 8])
                    valid_slot = pl.read(state, [0, STATE_VALID]) == 1
                    generation = pl.read(state, [0, STATE_GENERATION])
                    if valid_slot and generation == pl.tile.read(request_generations, [0, request]):
                        pos = pl.read(state, [0, STATE_ANCHOR])
                        limit = pl.read(state, [0, STATE_LIMIT])
                        if pos > 0 and pos + DSPARK_QUERY_WIDTH < limit and pos + DSPARK_QUERY_WIDTH <= rope_rows:
                            first = pos
                            if layer == 0:
                                anchor_token = pl.read(state_tokens, [request_slot, 0])
            buffer = pl.tile.full([1, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32, value=-1)
            buffer = pl.tile.move(buffer, target_memory=pl.Mem.Vec)
            indices = pl.reshape(buffer, [DSPARK_SWA_INDEX_WIDTH])
            if first > 0 and table_blocks > 0:
                prefix = pl.max(first - DSPARK_WINDOW, 0)
                visible = first - prefix + DSPARK_QUERY_WIDTH
                first_page = prefix // BLOCK_SIZE
                page_count = (first + DSPARK_QUERY_WIDTH - 1) // BLOCK_SIZE - first_page + 1
                pages = pl.create_tile([1, 8], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                for offset in pl.range(page_count):
                    page = (first_page + offset) % table_blocks
                    physical = pl.read(block_tables, [layer, request, page])
                    pl.tile.write(pages, [0, offset], physical)
                page_table = pl.reshape(pages, [8])
                prefix_u = pl.cast(prefix, pl.UINT32)
                visible_u = pl.cast(visible, pl.UINT32)
                first_page_u = pl.cast(first_page, pl.UINT32)
                with pl.reg_scope():
                    r_full = pl.reg.full_mask(lanes=64)
                    r_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    r_low = pl.reg.broadcast(BLOCK_SIZE - 1, lanes=64, dtype=pl.UINT32)
                    r_first_page = pl.reg.broadcast(first_page_u, lanes=64, dtype=pl.UINT32)
                    r_empty = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                    for segment in pl.hardware_loop(DSPARK_SWA_INDEX_WIDTH // 64):
                        r_column = pl.reg.adds(r_lane, pl.cast(segment * 64, pl.UINT32), r_full)
                        r_position = pl.reg.adds(r_column, prefix_u, r_full)
                        r_page = pl.reg.shift_rights(r_position, 7, r_full)
                        r_page = pl.reg.sub(r_page, r_first_page, r_full)
                        r_valid = pl.reg.compares(r_column, visible_u, r_full, predicate="lt")
                        r_physical = pl.reg.gather(page_table, r_page, r_valid)
                        r_base = pl.reg.muls(r_physical, BLOCK_SIZE, r_full)
                        r_offset_u = pl.reg.bitwise_and(r_position, r_low, r_full)
                        r_offset_i = pl.reg.interpret_cast(r_offset_u, dtype=pl.INT32)
                        r_slot = pl.reg.add(r_base, r_offset_i, r_full)
                        r_result = pl.reg.select(r_valid, r_slot, r_empty)
                        _written = pl.reg.store(indices, segment * 64, r_result)
            index_row = pl.reshape(indices, [1, DSPARK_SWA_INDEX_WIDTH])
            first_row = request * DSPARK_QUERY_WIDTH
            for offset in pl.range(pl.min(DSPARK_QUERY_WIDTH, MOE_TOKENS - first_row)):
                row = first_row + offset
                position = first + offset
                slot = pl.cast(-1, pl.INT32)
                if first > 0 and position < rope_rows and table_blocks > 0:
                    page = position // BLOCK_SIZE % table_blocks
                    physical = pl.read(block_tables, [layer, request, page])
                    if physical >= 0:
                        slot = pl.cast(physical * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT32)
                slot_tile = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(slot_tile, [0, 0], slot)
                pl.store(pl.set_validshape(slot_tile, 1, 1), [layer, row], padded_slots)
                pl.store(index_row, [layer * MOE_TOKENS + row, 0], flat_indices)
                if layer == 0:
                    token = pl.cast(0, pl.INT64)
                    if first > 0 and table_blocks > 0:
                        token = pl.cast(DSPARK_NOISE_TOKEN_ID, pl.INT64)
                        if offset == 0:
                            token = anchor_token
                    token_tile = pl.tile.create([1, 4], pl.INT64)
                    pl.tile.write(token_tile, [0, 0], token)
                    pl.store(pl.set_validshape(token_tile, 1, 1), [0, row], flat_padded_ids)
                    qkv_position = pl.cast(0, pl.INT32)
                    if first > 0 and position < rope_rows:
                        qkv_position = pl.cast(position, pl.INT32)
                    position_tile = pl.tile.create([1, 8], pl.INT32)
                    pl.tile.write(position_tile, [0, 0], qkv_position)
                    pl.store(pl.set_validshape(position_tile, 1, 1), [0, row], flat_qkv_positions)
                    mix = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                    pl.tile.write(mix, [0, 0], pl.cast(1.0, pl.FP32))
                    pl.store(pl.set_validshape(mix, 1, HC_MULT), [row, 0], pre_mix)
    return padded_ids, padded_slots, padded_indices, qkv_positions, pre_mix


@pl.jit.inline(auto_scope=False)
def dspark_query(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    state_tokens: pl.Tensor[[STATE_SLOTS_DYN, STATE_TOKEN_WIDTH], pl.INT64],
    state_meta: pl.Tensor[[STATE_SLOTS_DYN, REJECTION_STATE_META_WIDTH], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH, TABLE_DYN], pl.INT32],
    draft_rope_table: pl.Tensor[[ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    anchor_ids: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT64]],
    first_query_positions: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    proposal_row_indices: pl.Out[pl.Tensor],
    markov_initial: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_offsets: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_slots: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_stopped: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT8]],
    proposal_owner: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    embedding_weight: pl.Tensor[[VOCAB, D], pl.BF16],
    hc_attn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    hc_attn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    wqkv: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH // 64, D], pl.INT16],
    window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, C.ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    hc_ffn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    gate_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w1_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    routed_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    routed_w3: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w3_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w1: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MOE_INTER // MX_GROUP, D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    draft_x_hc: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.BF16]],
    draft_pre_mix: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32]],
    moe_workspace: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    local_batch: pl.Scalar[pl.INDEX],
    draft_eplb_l2p: pl.Tensor,
    draft_eplb_rc: pl.Tensor,
    use_eplb: pl.constexpr = False,
):
    validate_eplb_tables(draft_eplb_l2p, draft_eplb_rc, DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS, use_eplb)
    # MOE_TOKENS must cover batch * DSPARK_QUERY_WIDTH query rows.
    padded_ids = pl.create_tensor([MOE_TOKENS], dtype=pl.INT64)
    padded_slots = pl.create_tensor([DSPARK_DRAFT_LAYERS, MOE_TOKENS], dtype=pl.INT32)
    qkv_positions = pl.create_tensor([MOE_TOKENS], dtype=pl.INT32)
    padded_indices = pl.create_tensor([DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32)
    pre_mix = pl.reshape(draft_pre_mix, [MOE_TOKENS, HC_MULT])
    x_hc = pl.reshape(draft_x_hc, [MOE_TOKENS, HC_MULT, D])
    with pl.graph("dspark_query_inputs", calendar_hash=0):
        dspark_metadata(
            slot_ids, generations, state_tokens, state_meta, block_tables, draft_rope_table,
            anchor_ids, first_query_positions, proposal_row_indices,
            markov_initial,
            markov_offsets, markov_slots, markov_stopped, proposal_owner,
            padded_ids, padded_slots, padded_indices, qkv_positions, pre_mix,
            DECODE_BATCH, local_batch,
        )
        pack_rows = pl.tensor.dim(padded_ids, 0)
        pack_x_hc(padded_ids, embedding_weight, x_hc, pack_rows, hidden_tile=PACK_X_HC_TILE)

    fused_ffn = FUSE_DRAFT_FFN and pl.system.available_cluster_count() == 32
    force_topk = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
    if BALANCED_ROUTING and not use_eplb and not fused_ffn:
        initialize_balanced_routes(force_topk, DRAFT_TOKEN, rank, N_LOCAL_EXPERTS, TOPK)
    attention_output = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    attn_norm = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    payload = pl.create_tensor([MOE_TOKENS, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([D // 64, (MOE_TOKENS + 3) // 4 * 4], dtype=pl.INT16)
    attn_residual = pl.create_tensor([MOE_TOKENS, HC_MULT, D], dtype=pl.BF16)
    attn_pre = pl.create_tensor([MOE_TOKENS, HC_MULT, 1], dtype=pl.FP32)
    attn_post = pl.create_tensor([MOE_TOKENS, HC_MULT, 1], dtype=pl.FP32)
    attn_mix = pl.create_tensor([MOE_TOKENS, HC_MULT, HC_MULT], dtype=pl.FP32)
    ffn_input = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    moe_output = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    moe_residual = pl.create_tensor([MOE_TOKENS, HC_MULT, D], dtype=pl.BF16)
    moe_pre = pl.create_tensor([MOE_TOKENS, HC_MULT, 1], dtype=pl.FP32)
    moe_post = pl.create_tensor([MOE_TOKENS, HC_MULT, 1], dtype=pl.FP32)
    moe_mix = pl.create_tensor([MOE_TOKENS, HC_MULT, HC_MULT], dtype=pl.FP32)
    for layer in pl.range(DSPARK_DRAFT_LAYERS):
        weight_layer = layer % DRAFT_WEIGHT_BANK_SIZE
        layer_routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w1_scale[weight_layer]
        layer_routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN] = routed_w2_scale[weight_layer]
        layer_routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w3_scale[weight_layer]
        layer_shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w1_scale[weight_layer]
        layer_shared_w2_scale: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN] = shared_w2_scale[weight_layer]
        layer_shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w3_scale[weight_layer]
        layer_residual = attn_residual
        if layer == 0:
            layer_residual = x_hc
        if DRAFT_TOKEN > 0:
            if layer == 0:
                hc_pre(
                    layer_residual, pre_mix, hc_attn_fn[weight_layer], hc_attn_scale[weight_layer], hc_attn_base[weight_layer],
                    attn_norm_weight[weight_layer], attn_pre, attn_post, attn_mix, attn_norm, payload, scales,
                    64 if MOE_TOKENS <= 128 else 128, True,
                )
            else:
                mega_mhc(
                    moe_output[:DRAFT_TOKEN, :], moe_residual, moe_pre, moe_post, moe_mix,
                    hc_attn_fn[weight_layer], hc_attn_scale[weight_layer], hc_attn_base[weight_layer],
                    attn_norm_weight[weight_layer], attn_residual, attn_pre, attn_post, attn_mix, attn_norm, payload, scales,
                )
            layer_wqkv = wqkv[weight_layer]
            layer_kv_norm_weight = kv_norm_weight[weight_layer]
            layer_attn_sink = attn_sink[weight_layer]
            layer_wo_a = wo_a[weight_layer]
            layer_wo_a_scale = wo_a_scale[weight_layer]
            layer_wo_b = wo_b[weight_layer]
            layer_padded_slots = padded_slots[layer]
            layer_padded_indices = padded_indices[layer]
            layer_window_indices = layer_padded_indices[:DRAFT_TOKEN, :]
            layer_window_cache = window_cache[layer]
            with pl.graph("draft_attention", calendar_hash=0):
                dspark_attn(
                    payload, scales, layer_wqkv,
                    layer_kv_norm_weight, layer_attn_sink,
                    layer_wo_a, layer_wo_a_scale, layer_wo_b, wo_b_scale[weight_layer],
                    draft_rope_table, qkv_positions, layer_padded_slots,
                    layer_window_indices, layer_window_cache,
                    attention_output, DRAFT_TOKEN,
                )

        next_pre = moe_pre
        if layer == DSPARK_DRAFT_LAYERS - 1:
            next_pre = pl.reshape(pre_mix, [MOE_TOKENS, HC_MULT, 1])
        layer_gate_weight = gate_weight[weight_layer]
        layer_correction_bias = correction_bias[weight_layer]
        layer_routed_w1 = routed_w1[weight_layer]
        layer_routed_w2 = routed_w2[weight_layer]
        layer_routed_w3 = routed_w3[weight_layer]
        layer_shared_w1 = shared_w1[weight_layer]
        layer_shared_w2 = shared_w2[weight_layer]
        layer_shared_w3 = shared_w3[weight_layer]

        # The draft produces K rows per request. Keep HC and the gate
        # on the live prefix and let the expert kernel clear the output tail.
        with pl.graph("draft_megamoe", calendar_hash=0):
            if fused_ffn:
                hc_size = (DRAFT_TOKEN + 63) // 64 * 64 * 8 * (MIX_HC + 2)
                gate_size = MOE_TOKENS * MEGA_GATE_MAX_SPLITS * ((N_EXPERTS + 15) // 16 * 16)
                scratch_size = pl.max(hc_size, gate_size) + 2 * MOE_TOKENS * TOPK
                scratch = pl.create_tensor([scratch_size], dtype=pl.FP32)
                gate_bias = pl.reshape(layer_correction_bias, [1, N_EXPERTS])
                if use_eplb:
                    offset = pl.cast(weight_layer * N_EXPERTS, pl.INT32)
                else:
                    offset = pl.cast(FFN_NO_REPLICA_TABLE, pl.INT32)
                route_seed = pl.cast(rank * 7 + layer * 11, pl.INT32)
                live = attention_output[:DRAFT_TOKEN, :]
                active = pl.cast(DRAFT_TOKEN, pl.INT32)
                layer_function = hc_ffn_fn[weight_layer]
                layer_scale = hc_ffn_scale[weight_layer]
                layer_base = hc_ffn_base[weight_layer]
                layer_norm = ffn_norm_weight[weight_layer]
                with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="decode_draft_ffn"):
                    _decode_draft_ffn(
                        live, layer_residual, attn_pre, attn_post, attn_mix,
                        layer_function, layer_scale, layer_base, layer_norm, layer_gate_weight, gate_bias, draft_eplb_l2p, draft_eplb_rc,
                        layer_routed_w1, layer_routed_w1_scale, layer_routed_w3, layer_routed_w3_scale,
                        layer_routed_w2, layer_routed_w2_scale, layer_shared_w1, layer_shared_w1_scale,
                        layer_shared_w3, layer_shared_w3_scale, layer_shared_w2, layer_shared_w2_scale,
                        moe_workspace, moe_residual, next_pre, moe_post, moe_mix, moe_output, scratch,
                        MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET, 1, active,
                        offset, route_seed, rank, EP_SIZE, BALANCED_SLOTS,
                    )
            else:
                if DRAFT_TOKEN > 0:
                    mega_mhc_moe(
                        attention_output[:DRAFT_TOKEN, :], layer_residual, attn_pre, attn_post, attn_mix,
                        hc_ffn_fn[weight_layer], hc_ffn_scale[weight_layer], hc_ffn_base[weight_layer], ffn_norm_weight[weight_layer],
                        moe_residual, next_pre, moe_post, moe_mix,
                        ffn_input, moe_workspace, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET,
                    )
                if use_eplb:
                    moe_indices, moe_weights = route_decode_megamoe_eplb(
                        ffn_input, layer_gate_weight, layer_correction_bias, DRAFT_TOKEN,
                        draft_eplb_l2p, draft_eplb_rc, rank, layer,
                        N_LOCAL_EXPERTS, TOPK, N_EXPERTS, DRAFT_WEIGHT_BANK_SIZE, max_token=DRAFT_TOKEN,
                    )
                else:
                    moe_indices, moe_weights = route_decode_megamoe(
                        ffn_input, layer_gate_weight, layer_correction_bias, DRAFT_TOKEN, force_topk,
                        N_LOCAL_EXPERTS, TOPK, N_EXPERTS, max_token=DRAFT_TOKEN,
                    )
                megamoe(
                    moe_indices, ffn_input, moe_weights, moe_output,
                    layer_routed_w1, layer_routed_w1_scale, layer_routed_w3, layer_routed_w3_scale, layer_routed_w2, layer_routed_w2_scale,
                    layer_shared_w1, layer_shared_w1_scale, layer_shared_w3, layer_shared_w3_scale, layer_shared_w2, layer_shared_w2_scale,
                    moe_workspace, DRAFT_TOKEN, prepared_input=True, native_w13_layer=0,
                )
    if DRAFT_TOKEN > 0:
        hc_post(
            pl.slice(moe_output, [DRAFT_TOKEN, D], [0, 0]),
            pl.slice(moe_residual, [DRAFT_TOKEN, HC_MULT, D], [0, 0, 0]),
            pl.slice(moe_post, [DRAFT_TOKEN, HC_MULT, 1], [0, 0, 0]),
            pl.slice(moe_mix, [DRAFT_TOKEN, HC_MULT, HC_MULT], [0, 0, 0]),
            pl.slice(x_hc, [DRAFT_TOKEN, HC_MULT, D], [0, 0, 0]),
            D // 2, None, 0,
        )


@pl.jit(auto_scope=False)
def _validate_draft_metadata(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    state_tokens: pl.Tensor[[STATE_SLOTS_DYN, STATE_TOKEN_WIDTH], pl.INT64],
    state_meta: pl.Tensor[[STATE_SLOTS_DYN, REJECTION_STATE_META_WIDTH], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, TABLE_DYN], pl.INT32],
    draft_rope_table: pl.Tensor[[ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    padded_slots: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS], pl.INT32]],
    padded_indices: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], pl.INT32]],
    markov_initial: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_slots: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    proposal_owner: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    local_batch: pl.Scalar[pl.INDEX],
) -> None:
    """Expose draft pages and the Markov token, write slot and owner from the metadata kernel."""
    state_tokens.bind_dynamic(0, STATE_SLOTS_DYN)
    state_meta.bind_dynamic(0, STATE_SLOTS_DYN)
    block_tables.bind_dynamic(1, B_DYN)
    block_tables.bind_dynamic(2, TABLE_DYN)
    draft_rope_table.bind_dynamic(0, ROPE_ROWS_DYN)
    pl.system.set_outer_calendar_hash(B_DYN)
    request_rows = pl.tensor.dim(block_tables, 1)
    anchor_ids = pl.create_tensor([request_rows], dtype=pl.INT64)
    first_positions = pl.create_tensor([request_rows], dtype=pl.INT32)
    proposal_rows = pl.create_tensor([MOE_TOKENS], dtype=pl.INT32)
    markov_offsets = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    markov_stopped = pl.create_tensor([DECODE_BATCH], dtype=pl.INT8)
    padded_ids = pl.create_tensor([MOE_TOKENS], dtype=pl.INT64)
    qkv_positions = pl.create_tensor([MOE_TOKENS], dtype=pl.INT32)
    pre_mix = pl.create_tensor([MOE_TOKENS, HC_MULT], dtype=pl.FP32)
    dspark_metadata(
        slot_ids, generations, state_tokens, state_meta, block_tables, draft_rope_table,
        anchor_ids, first_positions, proposal_rows,
        markov_initial, markov_offsets, markov_slots, markov_stopped, proposal_owner,
        padded_ids, padded_slots, padded_indices, qkv_positions, pre_mix,
        request_rows, local_batch,
    )


def _build_draft_metadata_specs():
    """Cover page boundaries, duplicate owners, stale generations, and retained drafts."""
    from golden import ScalarSpec, TensorSpec

    requests = DECODE_BATCH - int(4 <= DECODE_BATCH <= 64)
    state_slots = DECODE_BATCH + 4
    table_rows, table_pages = DECODE_BATCH, 3
    rope_rows = (table_pages + 1) * BLOCK_SIZE
    table_shape = [DSPARK_DRAFT_LAYERS, table_rows, table_pages]
    block_tables = torch.arange(1, DSPARK_DRAFT_LAYERS * table_rows * table_pages + 1, dtype=torch.int32)
    block_tables = block_tables.reshape(table_shape)
    slot_ids = torch.arange(state_slots - 1, state_slots - DECODE_BATCH - 1, -1, dtype=torch.int32)
    generations = slot_ids + 1
    state_tokens = torch.zeros((state_slots, STATE_TOKEN_WIDTH), dtype=torch.int64)
    state_tokens[:, 0] = torch.arange(101, 101 + state_slots)
    state_meta = torch.zeros((state_slots, REJECTION_STATE_META_WIDTH), dtype=torch.int32)
    state_meta[:, STATE_VALID] = 1
    state_meta[:, STATE_GENERATION] = torch.arange(1, state_slots + 1)
    state_meta[:, STATE_ANCHOR] = BLOCK_SIZE - 1
    state_meta[::2, STATE_ANCHOR] = table_pages * BLOCK_SIZE - 1
    state_meta[:, STATE_LIMIT] = rope_rows
    if requests >= 7:
        # A stale earlier generation must not steal the last request's slot.
        slot_ids[1] = slot_ids[requests - 1]
        slot_ids[2] = -1
        slot_ids[requests - 2] = slot_ids[0]
        generations[requests - 2] = generations[0]
        state_meta[int(slot_ids[3]), STATE_DRAFT_COUNT] = 1
    slots_shape = [DSPARK_DRAFT_LAYERS, MOE_TOKENS]
    return [
        TensorSpec("slot_ids", [DECODE_BATCH], torch.int32, init_value=slot_ids),
        TensorSpec("generations", [DECODE_BATCH], torch.int32, init_value=generations),
        TensorSpec("state_tokens", list(state_tokens.shape), torch.int64, init_value=state_tokens),
        TensorSpec("state_meta", list(state_meta.shape), torch.int32, init_value=state_meta),
        TensorSpec("block_tables", table_shape, torch.int32, init_value=block_tables),
        TensorSpec("draft_rope_table", [rope_rows, ROPE_DIM], torch.float32, init_value=0),
        TensorSpec("padded_slots", slots_shape, torch.int32),
        TensorSpec("padded_indices", [*slots_shape, DSPARK_SWA_INDEX_WIDTH], torch.int32),
        TensorSpec("markov_initial", [DECODE_BATCH], torch.int32),
        TensorSpec("markov_slots", [DECODE_BATCH], torch.int32),
        TensorSpec("proposal_owner", [DECODE_BATCH], torch.int32),
        ScalarSpec("local_batch", torch.int64, requests, compile_runtime=True),
    ]


def _golden_draft_metadata(values):
    """Read reference page IDs directly from the original three-dimensional table."""
    table = values["block_tables"]
    table_pages = table.shape[-1]
    slots = values["padded_slots"].fill_(-1)
    indices = values["padded_indices"].fill_(-1)
    initial = values["markov_initial"].zero_()
    write_slots = values["markov_slots"].zero_()
    owners = values["proposal_owner"].fill_(-1)
    state_slots = values["state_meta"].shape[0]
    first_owner_by_slot: dict[int, int] = {}
    for request in range(values["local_batch"]):
        slot = int(values["slot_ids"][request])
        if not 0 <= slot < state_slots:
            continue
        meta = values["state_meta"][slot]
        if meta[STATE_VALID] != 1 or meta[STATE_GENERATION] != values["generations"][request]:
            continue
        anchor = int(meta[STATE_ANCHOR])
        end = anchor + DSPARK_QUERY_WIDTH
        if anchor <= 0 or end >= meta[STATE_LIMIT] or end > values["draft_rope_table"].shape[0]:
            continue
        initial[request] = values["state_tokens"][slot, 0]
        if meta[STATE_DRAFT_COUNT] == 0:
            owner = first_owner_by_slot.setdefault(slot, request)
            owners[request] = owner
            if owner == request:
                write_slots[request] = request + 1
        queries = torch.arange(anchor, end, dtype=torch.int32)
        history = torch.arange(max(anchor - DSPARK_WINDOW, 0), end, dtype=torch.int32)
        first_row = request * DSPARK_QUERY_WIDTH
        rows = slice(first_row, first_row + DSPARK_QUERY_WIDTH)
        query_pages = table[:, request, queries // BLOCK_SIZE % table_pages]
        history_pages = table[:, request, history // BLOCK_SIZE % table_pages]
        slots[:, rows] = query_pages * BLOCK_SIZE + queries % BLOCK_SIZE
        history_slots = history_pages * BLOCK_SIZE + history % BLOCK_SIZE
        indices[:, rows, :history.numel()] = history_slots[:, None, :]


if __name__ == "__main__":
    from dspark_attn import (
        build_context_kv_specs, build_context_quant_specs, golden_context_kv, golden_context_quant, validate_context_quant,
    )
    from golden import run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description="V4.1 DSpark context KV validation", allow_abbrev=False)
    parser.add_argument("--decode-batch", type=int, default=DECODE_BATCH)
    parser.add_argument("--decode-seq", type=int, default=C.DECODE_SEQ, help="Verification positions per request (K + 1)")
    parser.add_argument("--ep", type=int, default=C.EP_SIZE, choices=C.SUPPORTED_EP_SIZES)
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", default=",".join(str(rank) for rank in range(EP_SIZE)))
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    devices = [int(device) for device in args.device.split(",")]
    if len(devices) != EP_SIZE:
        parser.error(f"drafter needs {EP_SIZE} devices")

    config = {
        "backend_type": args.platform,
        "distributed_config": DistributedConfig(device_ids=devices, num_sub_workers=0),
        "execution_mode": False,
        "ring_heap": (2 * 1024**3, 2 * 1024**3, 1024**3, 512 * 1024**2),
    }
    result = run(
        a5_default_runtime="host_build_graph",
        runtime_dir=args.runtime_dir,
        fn=l3_dspark_prefill_context_kv,
        specs=build_context_kv_specs(),
        golden_fn=golden_context_kv,
        config=config,
        compile_only=args.compile_only,
        rtol=0,
        atol=0,
    )
    print(result)
    if not result.passed:
        raise SystemExit(1)

    if args.runtime_dir is None:
        quant_result = run(
            a5_default_runtime="host_build_graph",
            fn=validate_context_quant,
            specs=build_context_quant_specs(),
            golden_fn=golden_context_quant,
            config=dict(backend_type=args.platform, execution_mode=False, device_id=devices[0]),
            compile_only=args.compile_only,
            rtol=0,
            atol=0,
        )
        if not quant_result.passed:
            raise SystemExit(quant_result.error or 1)

        metadata_result = run(
            a5_default_runtime="host_build_graph",
            fn=_validate_draft_metadata,
            specs=_build_draft_metadata_specs(),
            golden_fn=_golden_draft_metadata,
            config=dict(backend_type=args.platform, execution_mode=False, device_id=devices[0]),
            compile_only=args.compile_only,
            rtol=0,
            atol=0,
        )
        if not metadata_result.passed:
            raise SystemExit(1)
