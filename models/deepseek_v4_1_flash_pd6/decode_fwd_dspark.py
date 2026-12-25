# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Run a proposal-first DSpark decode step for DeepSeek V4.1 Flash."""


# The standalone sparse check replays a single-device artifact. Run it
# before the full forward imports parse distributed weight metadata.
if __name__ == "__main__":
    import argparse

    from golden import run
    from sparse_graph import build_native_index_specs, golden_native_index, sparse_verify

    parser = argparse.ArgumentParser(description="Check PD6 native index publication, selection and reuse")
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--runtime-dir")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    result = run(
        fn=sparse_verify, specs=build_native_index_specs(), golden_fn=golden_native_index,
        runtime_dir=args.runtime_dir, compile_only=args.compile_only,
        config=dict(backend_type=args.platform, execution_mode=False, device_id=args.device),
        a5_default_runtime="host_build_graph", rtol=0, atol=0,
    )
    raise SystemExit(0 if result.passed else result.error or 1)


import pypto.language as pl
RAW_COUNT_2 = pl.dynamic("RAW_COUNT_2")
RAW_COUNT_8 = pl.dynamic("RAW_COUNT_8")
RAW_COUNT_14 = pl.dynamic("RAW_COUNT_14")
RAW_COUNT_20 = pl.dynamic("RAW_COUNT_20")
LOOKUP_COUNT = pl.dynamic("LOOKUP_COUNT")
import pypto.language.distributed as pld

from config import (
    BLOCK_SIZE,
    COMPRESSED_POOL_UNIT_ROWS,
    DECODE_SEQ,
    DSPARK_DRAFT_LAYERS,
    EP_SIZE,
    FLASH,
    DECODE_BATCH,
    LM_HEAD_TP_SIZE, WINDOW_CACHE_BYTES, COMPRESSED_CACHE_BYTES,
)
from decode_fwd import FWD_C1A_TABLE_DYN, FWD_C2A_TABLE_DYN
import decode_fwd as target_fwd
import dspark_drafter as draft
import markov
import decode_metadata as state_ops
from decode_fwd import decode_fwd
from hc import hc_head_norm, hc_head_norm_store
from models.deepseek_v4_1_flash.engram import engram_projection_codegen as engram_projection_codegen
from models.deepseek_v4_1_flash.lm_head import LM_HEAD_LOCAL_K_TILE, LM_HEAD_ONCE, VOCAB, lm_head, lm_head_project
from models.deepseek_v4_1_flash import lm_head as head
from dspark_drafter import DRAFT_WEIGHT_BANK_SIZE, dspark_kv, dspark_query
from sample import COMPACT_POOL_ROWS as POOL_ROWS, COMPACT_TOPK as COMPACT_K
from sample import dspark_rejection_sample, pad_logits
from markov import markov_propose, pad_proposal_hidden

from qkv_proj_rope import (
    KV_BALANCED_M_TILE, NATIVE_INDEXED_WEIGHT_BYTES, NATIVE_WEIGHT_BYTES, PROJ_M_TILE,
)
from models.deepseek_v4_1_flash.input_pack import VOCAB_DYN
from decode_metadata import (
    WINDOW_TABLE_DYN, REJECTION_STATE_META_WIDTH,
    decode_prepare, decode_accept, decode_publish,
)


ROWS = DECODE_SEQ
TARGET_ROWS = DECODE_BATCH * ROWS
PADDED_ROWS = (TARGET_ROWS + 15) // 16 * 16
DRAFT_PROJ_M_TILE, DRAFT_PROJ_MAD_N, DRAFT_PROJ_N_PAD, DRAFT_PROJ_SCALE_K = draft.dspark_proj_tiling(TARGET_ROWS)
DRAFT_PROJ_SINGLE_M = TARGET_ROWS <= DRAFT_PROJ_M_TILE
DRAFT_CONTEXT_KV_M_TILE = draft.CONTEXT_DECODE_M_TILE if TARGET_ROWS <= 256 else (
    KV_BALANCED_M_TILE if 4 * PROJ_M_TILE < TARGET_ROWS <= 4 * KV_BALANCED_M_TILE else PROJ_M_TILE
)
DRAFT_CONTEXT_KV_N_TILE = draft.CONTEXT_DECODE_N_TILE if TARGET_ROWS <= 256 else 64
D = FLASH.hidden_size
HC_MULT = FLASH.hc_mult
DRAFT_MOE_TOKENS = draft.MOE_TOKENS
WINDOW = FLASH.sliding_window



STATE_OPS_STATE_TOKEN_WIDTH = state_ops.STATE_TOKEN_WIDTH
STATE_OPS_ROWS = state_ops.ROWS
TARGET_FWD_T_DYN = target_fwd.T_DYN
TARGET_FWD_DSPARK_MAIN_IN = target_fwd.DSPARK_MAIN_IN
TARGET_FWD_WEIGHT_BANK_SIZE = target_fwd.WEIGHT_BANK_SIZE
TARGET_FWD_QKV_WEIGHT_BANK_SIZE = target_fwd.QKV_WEIGHT_BANK_SIZE
TARGET_FWD_MIX_HC = target_fwd.MIX_HC
TARGET_FWD_HC_DIM = target_fwd.HC_DIM
TARGET_FWD_Q_LORA = target_fwd.Q_LORA
TARGET_FWD_MX_GROUP = target_fwd.MX_GROUP
TARGET_FWD_LOCAL_H = target_fwd.LOCAL_H
TARGET_FWD_HEAD_DIM = target_fwd.HEAD_DIM
TARGET_FWD_LOCAL_O_GROUPS = target_fwd.LOCAL_O_GROUPS
TARGET_FWD_O_GROUP_IN = target_fwd.O_GROUP_IN
TARGET_FWD_O_LORA = target_fwd.O_LORA
TARGET_FWD_LOCAL_O_WIDTH = target_fwd.LOCAL_O_WIDTH
TARGET_FWD_ROPE_ROWS_DYN = target_fwd.ROPE_ROWS_DYN
TARGET_FWD_ROPE_DIM = target_fwd.ROPE_DIM
TARGET_FWD_FWD_ORI_BLOCKS_DYN = target_fwd.FWD_ORI_BLOCKS_DYN
TARGET_FWD_FWD_CMP_BLOCKS_DYN = target_fwd.FWD_CMP_BLOCKS_DYN
TARGET_FWD_FWD_INDEX_BLOCKS_DYN = target_fwd.FWD_INDEX_BLOCKS_DYN
TARGET_FWD_INDEX_DIM = target_fwd.INDEX_DIM
TARGET_FWD_INDEX_CACHE_GROUP = target_fwd.INDEX_CACHE_GROUP
TARGET_FWD_B_DYN = target_fwd.B_DYN
TARGET_FWD_FWD_C2A_TABLE_DYN = target_fwd.FWD_C2A_TABLE_DYN
TARGET_FWD_FWD_C1A_TABLE_DYN = target_fwd.FWD_C1A_TABLE_DYN
TARGET_FWD_C2A_SOURCE_COUNT = target_fwd.C2A_SOURCE_COUNT
TARGET_FWD_FWD_STATE_BLOCKS_DYN = target_fwd.FWD_STATE_BLOCKS_DYN
TARGET_FWD_STATE_CAPACITY = target_fwd.STATE_CAPACITY
TARGET_FWD_STATE_WIDTH = target_fwd.STATE_WIDTH
TARGET_FWD_KV_SOURCE_COUNT = target_fwd.KV_SOURCE_COUNT
TARGET_FWD_INDEX_SOURCE_COUNT = target_fwd.INDEX_SOURCE_COUNT
TARGET_FWD_INDEX_H = target_fwd.INDEX_H
TARGET_FWD_N_EXPERTS = target_fwd.N_EXPERTS
TARGET_FWD_N_LOCAL_EXPERTS = target_fwd.N_LOCAL_EXPERTS
TARGET_FWD_W1_DEVICE_ROWS = target_fwd.W1_DEVICE_ROWS
TARGET_FWD_WEIGHT_PANEL_BYTES = target_fwd.WEIGHT_PANEL_BYTES
TARGET_FWD_MOE_INTER = target_fwd.MOE_INTER
TARGET_FWD_W2_DEVICE_ROWS = target_fwd.W2_DEVICE_ROWS
TARGET_FWD_W3_DEVICE_ROWS = target_fwd.W3_DEVICE_ROWS
TARGET_FWD_VOCAB_PER_TP = head.VOCAB_PER_TP
TARGET_FWD_MAX_LOGIT_ROWS = PADDED_ROWS
TARGET_FWD_VOCAB = head.VOCAB
TARGET_FWD_SAMPLED_IDS_PAD = head.SAMPLED_IDS_PAD
STATE_OPS_TABLE_DYN = state_ops.TABLE_DYN
STATE_OPS_ROPE_ROWS_DYN = state_ops.ROPE_ROWS_DYN
STATE_OPS_ROPE_HALF = state_ops.ROPE_HALF
STATE_OPS_DSPARK_QUERY_WIDTH = state_ops.DSPARK_QUERY_WIDTH
DRAFT_EP_SIZE = draft.C.EP_SIZE
DRAFT_MAIN_IN = draft.MAIN_IN
DRAFT_B_DYN = draft.B_DYN
DRAFT_VOCAB = draft.VOCAB
DRAFT_MIX_HC = draft.MIX_HC
DRAFT_HC_DIM = draft.HC_DIM
DRAFT_Q_LORA = draft.Q_LORA
DRAFT_MX_GROUP = draft.MX_GROUP
DRAFT_LOCAL_H = draft.LOCAL_H
DRAFT_HEAD_DIM = draft.HEAD_DIM
DRAFT_LOCAL_O_GROUPS = draft.LOCAL_O_GROUPS
DRAFT_O_GROUP_IN = draft.O_GROUP_IN
DRAFT_O_LORA = draft.O_LORA
DRAFT_LOCAL_O_WIDTH = draft.LOCAL_O_WIDTH
DRAFT_ORI_BLOCKS_DYN = draft.C.ORI_BLOCKS_DYN
DRAFT_N_EXPERTS = draft.N_EXPERTS
DRAFT_N_LOCAL_EXPERTS = draft.N_LOCAL_EXPERTS
DRAFT_W1_DEVICE_ROWS = draft.W1_DEVICE_ROWS
DRAFT_WEIGHT_PANEL_BYTES = draft.WEIGHT_PANEL_BYTES
DRAFT_MOE_INTER = draft.MOE_INTER
DRAFT_W2_DEVICE_ROWS = draft.W2_DEVICE_ROWS
DRAFT_W3_DEVICE_ROWS = draft.W3_DEVICE_ROWS
DRAFT_DSPARK_QUERY_WIDTH = draft.DSPARK_QUERY_WIDTH
MARKOV_VOCAB_PER_TP = head.VOCAB_PER_TP
MARKOV_VOCAB = markov.VOCAB
MARKOV_MARKOV_RANK = markov.MARKOV_RANK
MARKOV_B_DYN = markov.B_DYN
MARKOV_DSPARK_QUERY_WIDTH = markov.DSPARK_QUERY_WIDTH
TARGET_FWD_GROUP_LOGIT_ROWS = LM_HEAD_TP_SIZE * PADDED_ROWS
MARKOV_GROUP_LOGIT_ROWS = markov.GROUP_LOGIT_ROWS
MARKOV_MAX_LOGIT_ROWS = markov.LOGIT_ROWS
MARKOV_COMPACT_ROWS = DECODE_BATCH * MARKOV_DSPARK_QUERY_WIDTH
MARKOV_COPY_TILE = (MARKOV_COMPACT_ROWS + 7) // 8 * 8


TARGET_MOE_WORKSPACE_BYTES = target_fwd.MOE_WORKSPACE_BYTES
DRAFT_MOE_WORKSPACE_BYTES = draft.MOE_WORKSPACE_BYTES


SMALL_HEAD_ROWS = 16
SMALL_HEAD_WIDTH = head.LM_HEAD_LOCAL_WIDTHS[32]
SMALL_HEAD_SLOT_BYTES = SMALL_HEAD_ROWS * SMALL_HEAD_WIDTH * 2


@pl.jit.inline(auto_scope=False)
def _decode_lm_head(
    hidden_states: pl.Tensor,
    lm_head_weight: pl.Tensor[[D, TARGET_FWD_VOCAB_PER_TP], pl.BF16, pl.NZ],
    logit_row_indices: pl.Tensor,
    logits: pl.Tensor,
    hidden_window: pld.DistributedTensor,
    hidden_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor,
    logits_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    num_rows: pl.constexpr,
):
    """Use one 16-row panel for small TP1 batches and the shared dispatcher otherwise."""
    if LM_HEAD_TP_SIZE == 1 and pl.tensor.dim(logits, 0) <= SMALL_HEAD_ROWS:
        lm_head_project(
            hidden_states, lm_head_weight, logit_row_indices, logits,
            SMALL_HEAD_ROWS, LM_HEAD_LOCAL_K_TILE, SMALL_HEAD_SLOT_BYTES, SMALL_HEAD_WIDTH, 3,
            False, LM_HEAD_ONCE,
        )
    else:
        lm_head(
            hidden_states, lm_head_weight, logit_row_indices, logits,
            hidden_window, hidden_done, logits_window, logits_done, rank, num_rows,
        )


@pl.jit.inline(auto_scope=False)
def _decode_fwd_dspark_body(
    slot_ids: pl.Tensor, generations: pl.Tensor, wqkv: pl.Tensor, wqkv_indexed: pl.Tensor, draft_wqkv: pl.Tensor,
    target_embedding_weight: pl.Tensor, target_window_table: pl.Tensor, target_c2a_table: pl.Tensor, target_c1a_table: pl.Tensor,
    hc_attn_fn: pl.Tensor, hc_attn_scale: pl.Tensor, hc_attn_base: pl.Tensor, attn_norm_weight: pl.Tensor, kv_norm_weight: pl.Tensor, attn_sink: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor, qkv_rope_tables: pl.Tensor,
    c2a_index_block_table: pl.Tensor, c1a_index_block_table: pl.Tensor,
    native_raw_2: pl.Tensor,
    native_raw_8: pl.Tensor,
    native_raw_14: pl.Tensor,
    native_history_2: pl.Tensor,
    native_history_8: pl.Tensor,
    native_history_14: pl.Tensor,
    native_complete: pl.Tensor,
    native_raw_20: pl.Tensor,
    native_history_20: pl.Tensor,
    native_c1a_lookup: pl.Tensor,
    c2a_compressor_wkv: pl.Tensor, c2a_compressor_wgate: pl.Tensor,
    c1a_compressor_wkv: pl.Tensor, state_block_table: pl.Tensor, compressor_norm_weight: pl.Tensor,
    index_wk: pl.Tensor, index_norm_weight: pl.Tensor, index_weights_proj: pl.Tensor,
    hc_ffn_fn: pl.Tensor, hc_ffn_scale: pl.Tensor, hc_ffn_base: pl.Tensor, ffn_norm_weight: pl.Tensor, gate_weight: pl.Tensor, correction_bias: pl.Tensor,
    routed_w1: pl.Tensor, routed_w1_scale: pl.Tensor, routed_w2: pl.Tensor, routed_w2_scale: pl.Tensor, routed_w3: pl.Tensor, routed_w3_scale: pl.Tensor,
    shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor, shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor, shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor,
    local_moe_tokens: pl.Scalar[pl.INT32], attention_count: pl.Scalar[pl.INT32],
    group_attention_count: pl.Scalar[pl.INT32], final_norm_weight: pl.Tensor, lm_head_weight: pl.Tensor,
    sampling_temperatures: pl.Tensor, sampling_top_ps: pl.Tensor, sampling_seeds: pl.Tensor,
    draft_table: pl.Tensor, draft_rope_table: pl.Tensor,
    draft_main_proj_weight: pl.Tensor, draft_main_proj_scale: pl.Tensor, draft_main_norm_weight: pl.Tensor, draft_embedding_weight: pl.Tensor,
    draft_hc_attn_fn: pl.Tensor, draft_hc_attn_scale: pl.Tensor, draft_hc_attn_base: pl.Tensor, draft_attn_norm_weight: pl.Tensor,
    draft_wkv: pl.Tensor, draft_wkv_scale: pl.Tensor, draft_kv_norm_weight: pl.Tensor, draft_attn_sink: pl.Tensor,
    draft_wo_a: pl.Tensor, draft_wo_a_scale: pl.Tensor, draft_wo_b: pl.Tensor, draft_wo_b_scale: pl.Tensor,
    draft_hc_ffn_fn: pl.Tensor, draft_hc_ffn_scale: pl.Tensor, draft_hc_ffn_base: pl.Tensor, draft_ffn_norm_weight: pl.Tensor,
    draft_gate_weight: pl.Tensor, draft_correction_bias: pl.Tensor,
    draft_routed_w1: pl.Tensor, draft_routed_w1_scale: pl.Tensor, draft_routed_w2: pl.Tensor, draft_routed_w2_scale: pl.Tensor,
    draft_routed_w3: pl.Tensor, draft_routed_w3_scale: pl.Tensor,
    draft_shared_w1: pl.Tensor, draft_shared_w1_scale: pl.Tensor, draft_shared_w2: pl.Tensor, draft_shared_w2_scale: pl.Tensor,
    draft_shared_w3: pl.Tensor, draft_shared_w3_scale: pl.Tensor,
    markov_final_norm_weight: pl.Tensor, markov_lm_head_weight: pl.Tensor,
    markov_markov_w1: pl.Tensor, markov_markov_w2: pl.Tensor, markov_confidence_weight: pl.Tensor,
    target_fwd_moe_workspace: pld.DistributedTensor, draft_moe_workspace: pld.DistributedTensor,
    markov_hidden_window: pld.DistributedTensor, markov_hidden_done: pld.DistributedTensor, markov_logits_window: pld.DistributedTensor, markov_logits_done: pld.DistributedTensor,
    sampling_hidden_window: pld.DistributedTensor, sampling_hidden_done: pld.DistributedTensor, sampling_logits_window: pld.DistributedTensor, sampling_logits_done: pld.DistributedTensor,
    state_tokens: pl.Tensor, state_meta: pl.Tensor,
    mtp_token_ids_pool: pl.Tensor, mtp_confidence_pool: pl.Tensor, mtp_logprobs_index_pool: pl.Tensor, mtp_logprobs_pool: pl.Tensor,
    window_cache_pool: pl.Tensor, compressed_cache_pool: pl.Tensor, index_cache_pool: pl.Tensor, index_cache_scale_pool: pl.Tensor,
    state_cache_pool: pl.Tensor, draft_window_cache: pl.Tensor,
    active_widths: pl.Tensor, x_hc: pl.Tensor, pre_mix: pl.Tensor, position_ids: pl.Tensor, request_ids: pl.Tensor,
    window_slots: pl.Tensor, window_indices: pl.Tensor, c2a_slots: pl.Tensor, c1a_slots: pl.Tensor, query_starts: pl.Tensor,
    sample_logits_buf: pl.Tensor, target_hidden_padded: pl.Tensor, target_sampled_ids: pl.Tensor, accepted_ids: pl.Tensor, accepted_counts: pl.Tensor,
    num_sampled: pl.Tensor, last_sampled: pl.Tensor, anchor_ids: pl.Tensor, first_query_positions: pl.Tensor,
    context_slots: pl.Tensor, context_rope_cos: pl.Tensor, context_rope_sin: pl.Tensor, query_rope_cos: pl.Tensor, query_rope_sin: pl.Tensor,
    draft_head_hidden: pl.Tensor, draft_ids: pl.Tensor, confidences: pl.Tensor, committed: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    eplb_l2p: pl.Tensor,
    eplb_rc: pl.Tensor,
    draft_eplb_l2p: pl.Tensor,
    draft_eplb_rc: pl.Tensor,
    forced_accept_counts: pl.Tensor,
    use_eplb: pl.constexpr = False,
    use_accept_control: pl.constexpr = False,
) -> None:
    # Compute the local request prefix and the common TP logit panel size.
    submitted_rows = pl.max(0, pl.min(attention_count, TARGET_ROWS))
    submitted_requests = (submitted_rows + ROWS - 1) // ROWS
    live_rows = pl.max(1, submitted_rows)
    group_rows = live_rows
    if LM_HEAD_TP_SIZE > 1:
        group_rows = pl.max(group_rows, group_attention_count)

    # Propose the current draft block.
    proposal_row_indices = pl.create_tensor([MARKOV_MAX_LOGIT_ROWS], dtype=pl.INT32)
    draft_x_hc = pl.create_tensor([DRAFT_MOE_TOKENS, HC_MULT, D], dtype=pl.BF16)
    draft_pre_mix = pl.create_tensor([DRAFT_MOE_TOKENS, HC_MULT], dtype=pl.FP32)
    markov_initial = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    markov_offsets = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    markov_slots = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    markov_stopped = pl.create_tensor([DECODE_BATCH], dtype=pl.INT8)
    proposal_owner = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    dspark_query(
        slot_ids, generations, state_tokens, state_meta, draft_table, draft_rope_table,
        anchor_ids, first_query_positions, proposal_row_indices,
        markov_initial,
        markov_offsets, markov_slots, markov_stopped, proposal_owner,
        draft_embedding_weight, draft_hc_attn_fn, draft_hc_attn_scale, draft_hc_attn_base,
        draft_attn_norm_weight,
        draft_wqkv,
        draft_kv_norm_weight, draft_attn_sink, draft_wo_a, draft_wo_a_scale,
        draft_wo_b, draft_wo_b_scale, draft_window_cache, draft_hc_ffn_fn, draft_hc_ffn_scale, draft_hc_ffn_base,
        draft_ffn_norm_weight, draft_gate_weight, draft_correction_bias, draft_routed_w1, draft_routed_w1_scale,
        draft_routed_w2, draft_routed_w2_scale, draft_routed_w3, draft_routed_w3_scale, draft_shared_w1,
        draft_shared_w1_scale, draft_shared_w2, draft_shared_w2_scale, draft_shared_w3, draft_shared_w3_scale,
        draft_x_hc, draft_pre_mix, draft_moe_workspace, rank, submitted_requests,
        draft_eplb_l2p, draft_eplb_rc, use_eplb=use_eplb,
    )
    markov_batch = pl.max(1, submitted_requests)
    markov_rows = markov_batch * MARKOV_DSPARK_QUERY_WIDTH
    markov_hidden = draft_x_hc[:markov_rows, :, :]
    markov_pre_mix = draft_pre_mix[:markov_rows, :]
    # Name the entire dynamic extent before passing the writable view to SPMD.
    markov_capacity = pl.tensor.dim(draft_head_hidden, 0) * MARKOV_DSPARK_QUERY_WIDTH
    markov_flat_hidden = pl.reshape(draft_head_hidden, [markov_capacity, D])
    markov_normalized = pl.create_tensor([markov_rows, D], dtype=pl.BF16)
    hc_head_norm_store(
        markov_hidden, markov_pre_mix, markov_final_norm_weight,
        markov_normalized, markov_flat_hidden, markov_rows, worker_limit=64,
    )
    group_requests = (pl.min(group_rows, TARGET_ROWS) + ROWS - 1) // ROWS
    markov_panel_rows = (group_requests * MARKOV_DSPARK_QUERY_WIDTH + 15) // 16 * 16
    markov_logits = pl.create_tensor([(DECODE_BATCH * MARKOV_DSPARK_QUERY_WIDTH + 15) // 16 * 16, MARKOV_VOCAB], dtype=pl.FP32)
    compact_logits = markov_logits[:MARKOV_COMPACT_ROWS, :]
    if markov_panel_rows < MARKOV_COMPACT_ROWS:
        compact_logits = pad_logits(compact_logits, markov_panel_rows, MARKOV_COMPACT_ROWS, ordered=False)
    _decode_lm_head(
        markov_normalized, markov_lm_head_weight, proposal_row_indices, markov_logits[:markov_panel_rows, :],
        markov_hidden_window, markov_hidden_done, markov_logits_window, markov_logits_done,
        rank, MARKOV_MAX_LOGIT_ROWS,
    )
    live_proposal_rows = submitted_requests * MARKOV_DSPARK_QUERY_WIDTH
    markov_overlap_end = pl.min(markov_panel_rows, MARKOV_COMPACT_ROWS)
    if live_proposal_rows < markov_overlap_end:
        compact_logits = pad_logits(compact_logits, live_proposal_rows, markov_overlap_end, ordered=True)

    # The Markov recurrence runs over the compiled capacity. Public outputs
    # may have a shorter request extent, so isolate its padded writes.
    output_requests = pl.tensor.dim(draft_head_hidden, 0)
    if output_requests < DECODE_BATCH:
        compact_hidden = pl.create_tensor([MARKOV_COMPACT_ROWS, D], dtype=pl.BF16)
        compact_hidden = pad_proposal_hidden(markov_flat_hidden, compact_hidden, live_proposal_rows, True)
        compact_draft_ids = pl.create_tensor([DECODE_BATCH, MARKOV_DSPARK_QUERY_WIDTH], dtype=pl.INT32)
        compact_confidences = pl.create_tensor([DECODE_BATCH, MARKOV_DSPARK_QUERY_WIDTH], dtype=pl.FP32)
    else:
        compact_hidden = markov_flat_hidden[:MARKOV_COMPACT_ROWS, :]
        if submitted_requests < DECODE_BATCH:
            compact_hidden = pad_proposal_hidden(compact_hidden, compact_hidden, live_proposal_rows, False)
        compact_draft_ids = draft_ids[:DECODE_BATCH, :]
        compact_confidences = confidences[:DECODE_BATCH, :]
    markov_propose(
        compact_logits, compact_hidden, markov_initial, first_query_positions,
        markov_markov_w1, markov_markov_w2, markov_confidence_weight,
        sampling_temperatures, sampling_top_ps, sampling_seeds, markov_offsets, markov_slots, markov_stopped,
        compact_draft_ids, compact_confidences, mtp_token_ids_pool, mtp_confidence_pool,
        mtp_logprobs_index_pool, mtp_logprobs_pool,
    )
    if output_requests < DECODE_BATCH:
        output_rows = output_requests * MARKOV_DSPARK_QUERY_WIDTH
        ids_flat = pl.reshape(compact_draft_ids, [1, MARKOV_COMPACT_ROWS])
        confidence_flat = pl.reshape(compact_confidences, [1, MARKOV_COMPACT_ROWS])
        public_ids = pl.reshape(draft_ids, [1, output_rows])
        public_confidence = pl.reshape(confidences, [1, output_rows])
        for worker in pl.spmd(1, name_hint="copy_compact_proposals"):
            id_tile = pl.load(ids_flat, [0, 0], [1, MARKOV_COPY_TILE], [1, output_rows])
            confidence_tile = pl.load(confidence_flat, [0, 0], [1, MARKOV_COPY_TILE], [1, output_rows])
            pl.store(id_tile, [0, 0], public_ids)
            pl.store(confidence_tile, [0, 0], public_confidence)
    # Prepare target rows from the anchor and draft tokens.
    local_x_hc = pl.create_tensor([PADDED_ROWS, HC_MULT, D], dtype=pl.BF16)
    local_pre_mix = pl.create_tensor([PADDED_ROWS, HC_MULT], dtype=pl.FP32)
    local_position_ids = pl.create_tensor([PADDED_ROWS], dtype=pl.INT32)
    local_request_ids = pl.create_tensor([PADDED_ROWS], dtype=pl.INT32)
    local_window_slots = pl.create_tensor([PADDED_ROWS], dtype=pl.INT32)
    local_window_indices = pl.create_tensor([PADDED_ROWS, WINDOW], dtype=pl.INT32)
    local_c2a_slots = pl.create_tensor([PADDED_ROWS], dtype=pl.INT64)
    local_c1a_slots = pl.create_tensor([PADDED_ROWS], dtype=pl.INT64)
    local_query_starts = pl.create_tensor([DECODE_BATCH + 1], dtype=pl.INT32)
    sample_row_indices = pl.create_tensor([PADDED_ROWS], dtype=pl.INT32)
    proposals = pl.create_tensor([TARGET_ROWS, TARGET_FWD_SAMPLED_IDS_PAD], dtype=pl.INT32)
    local_sampling_positions = pl.create_tensor([TARGET_ROWS], dtype=pl.INT32)
    target_embedding_weight.bind_dynamic(0, VOCAB_DYN)
    target_window_table.bind_dynamic(1, WINDOW_TABLE_DYN)
    target_c2a_table.bind_dynamic(1, FWD_C2A_TABLE_DYN)
    target_c1a_table.bind_dynamic(1, FWD_C1A_TABLE_DYN)
    decode_prepare(
        slot_ids, generations, state_tokens, state_meta,
        compact_draft_ids, proposal_owner, committed,
        active_widths, target_embedding_weight,
        target_window_table, target_c2a_table, target_c1a_table, local_x_hc,
        local_pre_mix, local_position_ids, local_request_ids, local_window_slots,
        local_window_indices, local_c2a_slots, local_c1a_slots, local_query_starts, sample_row_indices,
        proposals, local_sampling_positions, submitted_requests,
    )

    # Verify the draft block with the target model.
    local_target_hidden_padded = pl.create_tensor([PADDED_ROWS, TARGET_FWD_DSPARK_MAIN_IN], dtype=pl.BF16)
    qkv_rope_tables.bind_dynamic(1, TARGET_FWD_ROPE_ROWS_DYN)
    window_cache_pool.bind_dynamic(0, TARGET_FWD_FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, TARGET_FWD_FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, TARGET_FWD_FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, TARGET_FWD_FWD_INDEX_BLOCKS_DYN)
    native_raw_2.bind_dynamic(0, RAW_COUNT_2)
    native_raw_8.bind_dynamic(0, RAW_COUNT_8)
    native_raw_14.bind_dynamic(0, RAW_COUNT_14)
    native_raw_20.bind_dynamic(0, RAW_COUNT_20)
    native_c1a_lookup.bind_dynamic(0, LOOKUP_COUNT)
    c2a_index_block_table.bind_dynamic(0, TARGET_FWD_B_DYN)
    c2a_index_block_table.bind_dynamic(1, TARGET_FWD_FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(0, TARGET_FWD_B_DYN)
    c1a_index_block_table.bind_dynamic(1, TARGET_FWD_FWD_C1A_TABLE_DYN)
    state_block_table.bind_dynamic(0, TARGET_FWD_B_DYN)
    state_cache_pool.bind_dynamic(0, TARGET_FWD_FWD_STATE_BLOCKS_DYN)
    draft_table.bind_dynamic(2, STATE_OPS_TABLE_DYN)
    draft_rope_table.bind_dynamic(0, STATE_OPS_ROPE_ROWS_DYN)
    decode_fwd(
        wqkv, wqkv_indexed,
        local_x_hc, local_pre_mix, local_target_hidden_padded, hc_attn_fn,
        hc_attn_scale, hc_attn_base, attn_norm_weight,
        kv_norm_weight,
        attn_sink, wo_a, wo_a_scale, wo_b,
        qkv_rope_tables, local_window_slots, local_window_indices,
        window_cache_pool, compressed_cache_pool, local_request_ids, local_position_ids,
        index_cache_pool, index_cache_scale_pool, c2a_index_block_table, c1a_index_block_table, native_raw_2, native_raw_8, native_raw_14, native_history_2, native_history_8, native_history_14, native_complete, native_raw_20, native_history_20, native_c1a_lookup,
        c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv, local_query_starts,
        state_block_table, state_cache_pool, compressor_norm_weight, local_c2a_slots,
        local_c1a_slots, index_wk, index_norm_weight,
        index_weights_proj, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        ffn_norm_weight, gate_weight, correction_bias, routed_w1,
        routed_w2, routed_w3, shared_w1, shared_w2,
        shared_w3, target_fwd_moe_workspace, local_moe_tokens, attention_count, rank,
        wo_b_scale,
        routed_w1_scale, routed_w2_scale, routed_w3_scale,
        shared_w1_scale, shared_w2_scale, shared_w3_scale,
        eplb_l2p, eplb_rc, use_eplb=use_eplb,
    )
    captured_rows = pl.cast(pl.max(0, pl.min(local_moe_tokens, PADDED_ROWS)), pl.INT32)
    decode_publish(
        local_x_hc, local_pre_mix, local_target_hidden_padded, captured_rows,
        local_position_ids, local_request_ids, local_window_slots, local_window_indices,
        local_c2a_slots, local_c1a_slots, local_query_starts,
        x_hc, pre_mix, target_hidden_padded,
        position_ids, request_ids, window_slots, window_indices, c2a_slots, c1a_slots, query_starts,
    )
    head_rows = (pl.min(group_rows, TARGET_ROWS) + 15) // 16 * 16
    sample_hidden = local_x_hc[:head_rows, :, :]
    sample_pre_mix = local_pre_mix[:head_rows, :]
    sample_normalized = pl.create_tensor([head_rows, D], dtype=pl.BF16)
    hc_head_norm(sample_hidden, sample_pre_mix, final_norm_weight, sample_normalized, worker_limit=64)
    sample_logits = sample_logits_buf[:TARGET_ROWS, :]
    _decode_lm_head(
        sample_normalized, lm_head_weight, sample_row_indices, sample_logits_buf[:head_rows, :],
        sampling_hidden_window, sampling_hidden_done, sampling_logits_window, sampling_logits_done,
        rank, PADDED_ROWS,
    )
    dspark_rejection_sample(
        sample_logits, proposals, active_widths, sampling_temperatures, sampling_top_ps,
        sampling_seeds, local_sampling_positions, mtp_token_ids_pool,
        mtp_logprobs_index_pool, mtp_logprobs_pool, target_sampled_ids, submitted_rows,
    )
    target_hidden = decode_accept(
        slot_ids, generations, active_widths, target_sampled_ids,
        state_tokens, state_meta, accepted_ids, accepted_counts,
        num_sampled, last_sampled, anchor_ids, first_query_positions,
        local_target_hidden_padded, draft_table, draft_rope_table,
        context_slots, context_rope_cos, context_rope_sin, query_rope_cos, query_rope_sin,
        forced_accept_counts, use_accept_control=use_accept_control,
    )

    # Write draft KV for the accepted context.
    dspark_kv(
        target_hidden, draft_main_proj_weight, draft_main_proj_scale, draft_main_norm_weight,
        attention_count, context_slots, context_rope_cos, context_rope_sin,
        draft_wkv, draft_wkv_scale, draft_kv_norm_weight, draft_window_cache,
        DRAFT_WEIGHT_BANK_SIZE, DRAFT_PROJ_M_TILE, DRAFT_PROJ_MAD_N, DRAFT_PROJ_N_PAD, DRAFT_PROJ_SCALE_K,
        DRAFT_PROJ_SINGLE_M, DRAFT_CONTEXT_KV_M_TILE, DRAFT_CONTEXT_KV_N_TILE, draft.CONTEXT_DECODE_PUBLISH_ROW_TILE,
        proj_dynamic=False,
    )
    if LM_HEAD_TP_SIZE > 1:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="all_signal_clear", allow_early_resolve=False):
            anchor = pl.read(accepted_counts, [0])
            zero = pl.cast(0, pl.INT32)
            for peer in pl.range(LM_HEAD_TP_SIZE):
                pl.write(sampling_hidden_done, [peer, 0], zero)
                pl.write(sampling_logits_done, [peer, 0], zero)
                pl.write(markov_hidden_done, [peer, 0], zero)
                pl.write(markov_logits_done, [peer, 0], zero)
            pl.write(accepted_counts, [0], anchor)


@pl.jit(auto_scope=False)
def l2_decode_fwd_dspark_kernel(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    wqkv: pl.Tensor[[TARGET_FWD_QKV_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    wqkv_indexed: pl.Tensor[[TARGET_FWD_INDEX_SOURCE_COUNT, NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    draft_wqkv: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    target_embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    target_window_table: pl.Tensor[[DECODE_BATCH, WINDOW_TABLE_DYN], pl.INT32],
    target_c2a_table: pl.Tensor[[DECODE_BATCH, FWD_C2A_TABLE_DYN], pl.INT32],
    target_c1a_table: pl.Tensor[[DECODE_BATCH, FWD_C1A_TABLE_DYN], pl.INT32],
    hc_attn_fn: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_MIX_HC, TARGET_FWD_HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * D], pl.BF16],
    kv_norm_weight: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_LOCAL_O_GROUPS, TARGET_FWD_O_LORA, TARGET_FWD_O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_LOCAL_O_GROUPS, TARGET_FWD_O_GROUP_IN // 64, TARGET_FWD_O_LORA], pl.INT16],
    wo_b: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE, D, TARGET_FWD_LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (TARGET_FWD_LOCAL_O_WIDTH // 64), D], pl.INT16],
    qkv_rope_tables: pl.Tensor[[2, TARGET_FWD_ROPE_ROWS_DYN, TARGET_FWD_ROPE_DIM], pl.FP32],
    c2a_index_block_table: pl.Tensor[[TARGET_FWD_B_DYN, TARGET_FWD_FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[TARGET_FWD_B_DYN, TARGET_FWD_FWD_C1A_TABLE_DYN], pl.INT32],
    native_raw_2: pl.Tensor[[RAW_COUNT_2, 65536], pl.UINT8],
    native_raw_8: pl.Tensor[[RAW_COUNT_8, 65536], pl.UINT8],
    native_raw_14: pl.Tensor[[RAW_COUNT_14, 65536], pl.UINT8],
    native_history_2: pl.Tensor[[TARGET_FWD_B_DYN, TARGET_FWD_FWD_C2A_TABLE_DYN], pl.INT32],
    native_history_8: pl.Tensor[[TARGET_FWD_B_DYN, TARGET_FWD_FWD_C2A_TABLE_DYN], pl.INT32],
    native_history_14: pl.Tensor[[TARGET_FWD_B_DYN, TARGET_FWD_FWD_C2A_TABLE_DYN], pl.INT32],
    native_complete: pl.Tensor[[TARGET_FWD_B_DYN], pl.INT32],
    native_raw_20: pl.Tensor[[RAW_COUNT_20, 58368], pl.UINT8],
    native_history_20: pl.Tensor[[TARGET_FWD_B_DYN, TARGET_FWD_FWD_C1A_TABLE_DYN], pl.INT32],
    native_c1a_lookup: pl.Tensor[[LOOKUP_COUNT], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[TARGET_FWD_C2A_SOURCE_COUNT, D, TARGET_FWD_HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[TARGET_FWD_C2A_SOURCE_COUNT, D, TARGET_FWD_HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, TARGET_FWD_HEAD_DIM], pl.BF16, pl.NZ],
    state_block_table: pl.Tensor[[TARGET_FWD_B_DYN, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[TARGET_FWD_KV_SOURCE_COUNT * TARGET_FWD_HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[TARGET_FWD_INDEX_SOURCE_COUNT, TARGET_FWD_HEAD_DIM, TARGET_FWD_INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[TARGET_FWD_INDEX_SOURCE_COUNT * TARGET_FWD_INDEX_DIM], pl.BF16],
    index_weights_proj: pl.Tensor[[TARGET_FWD_INDEX_SOURCE_COUNT, D, TARGET_FWD_INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_MIX_HC, TARGET_FWD_HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_N_LOCAL_EXPERTS, TARGET_FWD_W1_DEVICE_ROWS, TARGET_FWD_WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w1_scale: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (TARGET_FWD_N_LOCAL_EXPERTS * (D // TARGET_FWD_MX_GROUP)), TARGET_FWD_MOE_INTER], pl.FP8E8M0],
    routed_w2: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_N_LOCAL_EXPERTS, TARGET_FWD_W2_DEVICE_ROWS, TARGET_FWD_WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w2_scale: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (TARGET_FWD_N_LOCAL_EXPERTS * (TARGET_FWD_MOE_INTER // TARGET_FWD_MX_GROUP)), D], pl.FP8E8M0],
    routed_w3: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_N_LOCAL_EXPERTS, TARGET_FWD_W3_DEVICE_ROWS, TARGET_FWD_WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w3_scale: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (TARGET_FWD_N_LOCAL_EXPERTS * (D // TARGET_FWD_MX_GROUP)), TARGET_FWD_MOE_INTER], pl.FP8E8M0],
    shared_w1: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE, D, TARGET_FWD_MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (D // TARGET_FWD_MX_GROUP), TARGET_FWD_MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE, TARGET_FWD_MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (TARGET_FWD_MOE_INTER // TARGET_FWD_MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE, D, TARGET_FWD_MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (D // TARGET_FWD_MX_GROUP), TARGET_FWD_MOE_INTER], pl.FP8E8M0],
    local_moe_tokens: pl.Scalar[pl.INT32],
    attention_count: pl.Scalar[pl.INT32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[D, TARGET_FWD_VOCAB_PER_TP], pl.BF16, pl.NZ],
    sampling_temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    sampling_top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    sampling_seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    draft_table: pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH, STATE_OPS_TABLE_DYN], pl.INT32],
    draft_rope_table: pl.Tensor[[STATE_OPS_ROPE_ROWS_DYN, 2 * STATE_OPS_ROPE_HALF], pl.FP32],
    draft_main_proj_weight: pl.Tensor[[D, DRAFT_MAIN_IN], pl.FP8E4M3FN],
    draft_main_proj_scale: pl.Tensor[[DRAFT_MAIN_IN // DRAFT_MX_GROUP, D], pl.FP8E8M0],
    draft_main_norm_weight: pl.Tensor[[D], pl.BF16],
    draft_embedding_weight: pl.Tensor[[DRAFT_VOCAB, D], pl.BF16],
    draft_hc_attn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MIX_HC, DRAFT_HC_DIM], pl.FP32],
    draft_hc_attn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    draft_hc_attn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MIX_HC], pl.FP32],
    draft_attn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    draft_wkv: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, DRAFT_HEAD_DIM], pl.FP8E4M3FN],
    draft_wkv_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // DRAFT_MX_GROUP, DRAFT_HEAD_DIM], pl.FP8E8M0],
    draft_kv_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_HEAD_DIM], pl.BF16],
    draft_attn_sink: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_LOCAL_H], pl.FP32],
    draft_wo_a: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_LOCAL_O_GROUPS, DRAFT_O_LORA, DRAFT_O_GROUP_IN], pl.FP8E4M3FN],
    draft_wo_a_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_LOCAL_O_GROUPS, DRAFT_O_GROUP_IN // 64, DRAFT_O_LORA], pl.INT16],
    draft_wo_b: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, DRAFT_LOCAL_O_WIDTH], pl.FP8E4M3FN],
    draft_wo_b_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_LOCAL_O_WIDTH // 64, D], pl.INT16],
    draft_hc_ffn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MIX_HC, DRAFT_HC_DIM], pl.FP32],
    draft_hc_ffn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    draft_hc_ffn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MIX_HC], pl.FP32],
    draft_ffn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    draft_gate_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_EXPERTS, D], pl.BF16],
    draft_correction_bias: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_EXPERTS], pl.FP32],
    draft_routed_w1: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS, DRAFT_W1_DEVICE_ROWS, DRAFT_WEIGHT_PANEL_BYTES], pl.UINT8],
    draft_routed_w1_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS * (D // DRAFT_MX_GROUP), DRAFT_MOE_INTER], pl.FP8E8M0],
    draft_routed_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS, DRAFT_W2_DEVICE_ROWS, DRAFT_WEIGHT_PANEL_BYTES], pl.UINT8],
    draft_routed_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS * (DRAFT_MOE_INTER // DRAFT_MX_GROUP), D], pl.FP8E8M0],
    draft_routed_w3: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS, DRAFT_W3_DEVICE_ROWS, DRAFT_WEIGHT_PANEL_BYTES], pl.UINT8],
    draft_routed_w3_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS * (D // DRAFT_MX_GROUP), DRAFT_MOE_INTER], pl.FP8E8M0],
    draft_shared_w1: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, DRAFT_MOE_INTER], pl.FP8E4M3FN],
    draft_shared_w1_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // DRAFT_MX_GROUP, DRAFT_MOE_INTER], pl.FP8E8M0],
    draft_shared_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MOE_INTER, D], pl.FP8E4M3FN],
    draft_shared_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MOE_INTER // DRAFT_MX_GROUP, D], pl.FP8E8M0],
    draft_shared_w3: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, DRAFT_MOE_INTER], pl.FP8E4M3FN],
    draft_shared_w3_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // DRAFT_MX_GROUP, DRAFT_MOE_INTER], pl.FP8E8M0],
    markov_final_norm_weight: pl.Tensor[[D], pl.BF16],
    markov_lm_head_weight: pl.Tensor[[D, MARKOV_VOCAB_PER_TP], pl.BF16, pl.NZ],
    markov_markov_w1: pl.Tensor[[MARKOV_VOCAB, MARKOV_MARKOV_RANK], pl.BF16],
    markov_markov_w2: pl.Tensor[[MARKOV_VOCAB, MARKOV_MARKOV_RANK], pl.BF16],
    markov_confidence_weight: pl.Tensor[[1, D + MARKOV_MARKOV_RANK], pl.BF16],
    target_fwd_moe_workspace: pl.InOut[pld.DistributedTensor[[TARGET_MOE_WORKSPACE_BYTES], pl.UINT8]],
    draft_moe_workspace: pl.InOut[pld.DistributedTensor[[DRAFT_MOE_WORKSPACE_BYTES], pl.UINT8]],
    markov_hidden_window: pl.InOut[pld.DistributedTensor[[MARKOV_GROUP_LOGIT_ROWS, D], pl.BF16]],
    markov_hidden_done: pl.InOut[pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32]],
    markov_logits_window: pl.InOut[pld.DistributedTensor[[MARKOV_MAX_LOGIT_ROWS, MARKOV_VOCAB], pl.BF16]],
    markov_logits_done: pl.InOut[pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32]],
    sampling_hidden_window: pl.InOut[pld.DistributedTensor[[TARGET_FWD_GROUP_LOGIT_ROWS, D], pl.BF16]],
    sampling_hidden_done: pl.InOut[pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32]],
    sampling_logits_window: pl.InOut[pld.DistributedTensor[[TARGET_FWD_MAX_LOGIT_ROWS, TARGET_FWD_VOCAB], pl.BF16]],
    sampling_logits_done: pl.InOut[pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32]],
    state_tokens: pl.InOut[pl.Tensor[[DECODE_BATCH, STATE_OPS_STATE_TOKEN_WIDTH], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    mtp_token_ids_pool: pl.InOut[pl.Tensor[[POOL_ROWS], pl.INT32]],
    mtp_confidence_pool: pl.InOut[pl.Tensor[[POOL_ROWS], pl.FP32]],
    mtp_logprobs_index_pool: pl.InOut[pl.Tensor[[POOL_ROWS, COMPACT_K], pl.INT32]],
    mtp_logprobs_pool: pl.InOut[pl.Tensor[[POOL_ROWS, COMPACT_K], pl.FP32]],
    window_cache_pool: pl.InOut[pl.Tensor[[TARGET_FWD_FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[TARGET_FWD_FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache_pool: pl.InOut[pl.Tensor[[TARGET_FWD_FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, TARGET_FWD_INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[pl.Tensor[[TARGET_FWD_FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, TARGET_FWD_INDEX_DIM // TARGET_FWD_INDEX_CACHE_GROUP], pl.FP8E8M0]],
    state_cache_pool: pl.InOut[pl.Tensor[[TARGET_FWD_FWD_STATE_BLOCKS_DYN, TARGET_FWD_STATE_CAPACITY, TARGET_FWD_STATE_WIDTH], pl.FP32]],
    draft_window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, DRAFT_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    active_widths: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    x_hc: pl.Out[pl.Tensor[[PADDED_ROWS, HC_MULT, D], pl.BF16]],
    pre_mix: pl.Out[pl.Tensor[[PADDED_ROWS, HC_MULT], pl.FP32]],
    position_ids: pl.Out[pl.Tensor[[PADDED_ROWS], pl.INT32]],
    request_ids: pl.Out[pl.Tensor[[PADDED_ROWS], pl.INT32]],
    window_slots: pl.Out[pl.Tensor[[PADDED_ROWS], pl.INT64]],
    window_indices: pl.Out[pl.Tensor[[PADDED_ROWS, WINDOW], pl.INT32]],
    c2a_slots: pl.Out[pl.Tensor[[PADDED_ROWS], pl.INT64]],
    c1a_slots: pl.Out[pl.Tensor[[PADDED_ROWS], pl.INT64]],
    query_starts: pl.Out[pl.Tensor[[DECODE_BATCH + 1], pl.INT32]],
    sample_logits_buf: pl.Out[pl.Tensor[[PADDED_ROWS, VOCAB], pl.FP32]],
    target_hidden_padded: pl.Out[pl.Tensor[[PADDED_ROWS, TARGET_FWD_DSPARK_MAIN_IN], pl.BF16]],
    target_sampled_ids: pl.Out[pl.Tensor[[TARGET_ROWS, TARGET_FWD_SAMPLED_IDS_PAD], pl.INT32]],
    accepted_ids: pl.Out[pl.Tensor[[DECODE_BATCH, STATE_OPS_ROWS], pl.INT32]],
    accepted_counts: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    num_sampled: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    last_sampled: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT64]],
    anchor_ids: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT64]],
    first_query_positions: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    context_slots: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH * STATE_OPS_ROWS], pl.INT64]],
    context_rope_cos: pl.Out[pl.Tensor[[DECODE_BATCH * STATE_OPS_ROWS, STATE_OPS_ROPE_HALF], pl.FP32]],
    context_rope_sin: pl.Out[pl.Tensor[[DECODE_BATCH * STATE_OPS_ROWS, STATE_OPS_ROPE_HALF], pl.FP32]],
    query_rope_cos: pl.Out[pl.Tensor[[DECODE_BATCH * STATE_OPS_DSPARK_QUERY_WIDTH, STATE_OPS_ROPE_HALF], pl.FP32]],
    query_rope_sin: pl.Out[pl.Tensor[[DECODE_BATCH * STATE_OPS_DSPARK_QUERY_WIDTH, STATE_OPS_ROPE_HALF], pl.FP32]],
    draft_head_hidden: pl.Out[pl.Tensor[[DRAFT_B_DYN, DRAFT_DSPARK_QUERY_WIDTH, D], pl.BF16]],
    draft_ids: pl.Out[pl.Tensor[[MARKOV_B_DYN, MARKOV_DSPARK_QUERY_WIDTH], pl.INT32]],
    confidences: pl.Out[pl.Tensor[[MARKOV_B_DYN, MARKOV_DSPARK_QUERY_WIDTH], pl.FP32]],
    committed: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
) -> None:
    """Bind rank-local launch counts for the Engram-disabled PD6 serving graph."""
    pl.static_assert(EP_SIZE == 8 and LM_HEAD_TP_SIZE == 1, "Expected EP8 TP1")
    pl.static_assert(
        (ROWS == 4 and DECODE_BATCH == 8) or (ROWS == 6 and (DECODE_BATCH == 8 or DECODE_BATCH == 10)),
        "Expected K3 B8, K5 B8 or K5 B10",
    )
    pl.static_assert(TARGET_FWD_WEIGHT_BANK_SIZE == 40 and DRAFT_WEIGHT_BANK_SIZE == 3, "Expected full banks")
    pl.static_assert(TARGET_FWD_N_LOCAL_EXPERTS == 48 and DRAFT_N_LOCAL_EXPERTS == 16, "Expected EP8 weights")
    bucket = pl.cast(attention_count, pl.UINT64) * pl.cast(1315423911, pl.UINT64) + pl.cast(local_moe_tokens, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(draft_head_hidden, 0), pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    _decode_fwd_dspark_body(
        slot_ids, generations, wqkv, wqkv_indexed, draft_wqkv,
        target_embedding_weight, target_window_table, target_c2a_table, target_c1a_table,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, kv_norm_weight, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale, qkv_rope_tables,
        c2a_index_block_table, c1a_index_block_table, native_raw_2, native_raw_8, native_raw_14, native_history_2, native_history_8, native_history_14, native_complete, native_raw_20, native_history_20, native_c1a_lookup, c2a_compressor_wkv, c2a_compressor_wgate,
        c1a_compressor_wkv, state_block_table, compressor_norm_weight,
        index_wk, index_norm_weight, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias,
        routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
        shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
        local_moe_tokens, attention_count, attention_count, final_norm_weight, lm_head_weight,
        sampling_temperatures, sampling_top_ps, sampling_seeds,
        draft_table, draft_rope_table,
        draft_main_proj_weight, draft_main_proj_scale, draft_main_norm_weight, draft_embedding_weight,
        draft_hc_attn_fn, draft_hc_attn_scale, draft_hc_attn_base, draft_attn_norm_weight,
        draft_wkv, draft_wkv_scale, draft_kv_norm_weight, draft_attn_sink,
        draft_wo_a, draft_wo_a_scale, draft_wo_b, draft_wo_b_scale,
        draft_hc_ffn_fn, draft_hc_ffn_scale, draft_hc_ffn_base, draft_ffn_norm_weight,
        draft_gate_weight, draft_correction_bias,
        draft_routed_w1, draft_routed_w1_scale, draft_routed_w2, draft_routed_w2_scale,
        draft_routed_w3, draft_routed_w3_scale,
        draft_shared_w1, draft_shared_w1_scale, draft_shared_w2, draft_shared_w2_scale,
        draft_shared_w3, draft_shared_w3_scale,
        markov_final_norm_weight, markov_lm_head_weight,
        markov_markov_w1, markov_markov_w2, markov_confidence_weight,
        target_fwd_moe_workspace, draft_moe_workspace,
        markov_hidden_window, markov_hidden_done, markov_logits_window, markov_logits_done,
        sampling_hidden_window, sampling_hidden_done, sampling_logits_window, sampling_logits_done,
        state_tokens, state_meta,
        mtp_token_ids_pool, mtp_confidence_pool, mtp_logprobs_index_pool, mtp_logprobs_pool,
        window_cache_pool, compressed_cache_pool, index_cache_pool, index_cache_scale_pool,
        state_cache_pool, draft_window_cache,
        active_widths, x_hc, pre_mix, position_ids, request_ids,
        window_slots, window_indices, c2a_slots, c1a_slots, query_starts,
        sample_logits_buf, target_hidden_padded, target_sampled_ids, accepted_ids, accepted_counts,
        num_sampled, last_sampled, anchor_ids, first_query_positions,
        context_slots, context_rope_cos, context_rope_sin, query_rope_cos, query_rope_sin,
        draft_head_hidden, draft_ids, confidences, committed,
        rank,
        slot_ids, slot_ids, slot_ids, slot_ids, slot_ids,
        use_eplb=False, use_accept_control=False,
    )
