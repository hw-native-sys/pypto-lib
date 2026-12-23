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
"""Run a proposal-first DSpark decode step for DeepSeek V4.1 Flash."""


import pypto.language as pl
import pypto.language.distributed as pld

if __name__ == "__main__":
    import sys

    # Fresh smoke runs select bounded weights and packed panels for both child kernels.
    if not any(arg.partition("=")[0] == "--runtime-dir" for arg in sys.argv[1:]):
        sys.argv[1:1] = ["--weight-bank-size", "1", "--draft-weight-bank-size", "1", "--packed-routed-weights"]

from config import (
    BLOCK_SIZE,
    C2A_STORAGE_ROWS,
    COMPRESSED_POOL_UNIT_ROWS,
    DECODE_SEQ,
    DSPARK_DRAFT_LAYERS,
    EP_SIZE,
    FLASH,
    DECODE_BATCH,
    LM_HEAD_TP_SIZE, SUPPORTED_LM_HEAD_TP_SIZES, WINDOW_CACHE_BYTES, COMPRESSED_CACHE_BYTES,
)
from quant import unpack_quantized_cache
from utils import forward_tensor_annotation
from mega_moe import forward_routed_weight_spec
from decode_fwd import FWD_C1A_TABLE_DYN, FWD_C2A_TABLE_DYN
import decode_fwd as target_fwd
import dspark_drafter as draft
import markov
import decode_metadata as state_ops
from decode_fwd import _decode_fwd_impl
from engram import (
    ENGRAM_STORAGE,
    ENGRAM_GROUP_SIZE, ENGRAM_HISTORY,
    add_engram_arguments, dspark_engram_hash, engram_projection_codegen, validate_engram_group,
)
from hc import hc_head_norm, hc_head_norm_store
from lm_head import DECODE_HEAD_ALIGNMENT, VOCAB, lm_head
import lm_head as head
from dspark_attn import MAIN_IN as DRAFT_MAIN_IN, decode_dspark_kv
from dspark_drafter import DRAFT_WEIGHT_BANK_SIZE, dspark_query
from sample import COMPACT_POOL_ROWS as POOL_ROWS, COMPACT_TOPK as COMPACT_K
from sample import dspark_rejection_sample, pad_logits
from markov import markov_propose, pad_proposal_hidden

from qkv_proj_rope import (
    NATIVE_INDEXED_WEIGHT_BYTES, NATIVE_WEIGHT_BYTES, zero_qkv_proj_weights,
)
from input_pack import VOCAB_DYN
from decode_metadata import (
    STATE_ENGRAM_HISTORY_START, WINDOW_TABLE_DYN, REJECTION_STATE_META_WIDTH,
    decode_prepare, decode_accept, decode_publish,
)


ROWS = DECODE_SEQ
TARGET_ROWS = DECODE_BATCH * ROWS
PADDED_ROWS = (TARGET_ROWS + 15) // 16 * 16
D = FLASH.hidden_size
HC_MULT = FLASH.hc_mult
DRAFT_MOE_TOKENS = draft.MOE_TOKENS
WINDOW = FLASH.sliding_window



STATE_OPS_STATE_TOKEN_WIDTH = state_ops.STATE_TOKEN_WIDTH
STATE_OPS_ROWS = state_ops.ROWS
TARGET_FWD_T_DYN = target_fwd.T_DYN
TARGET_FWD_ENGRAM_K = target_fwd.ENGRAM_K
TARGET_FWD_ENGRAM_WEIGHT_N = target_fwd.ENGRAM_WEIGHT_N
TARGET_FWD_ENGRAM_ROWS = target_fwd.ENGRAM_ROWS
ENGRAM_ROWS_1, ENGRAM_ROWS_14 = FLASH.engram_num_embeddings
TARGET_FWD_ENGRAM_SHARD_ROWS = target_fwd.ENGRAM_SHARD_ROWS
TARGET_FWD_ENGRAM_ROW_BYTES = target_fwd.ENGRAM_ROW_BYTES
TARGET_FWD_N_HASH_COLS = target_fwd.N_HASH_COLS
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


@pl.jit.inline(auto_scope=False)
def _decode_fwd_dspark_body(
    slot_ids: pl.Tensor, generations: pl.Tensor, wqkv: pl.Tensor, wqkv_indexed: pl.Tensor, draft_wqkv: pl.Tensor,
    target_embedding_weight: pl.Tensor, target_window_table: pl.Tensor, target_c2a_table: pl.Tensor, target_c1a_table: pl.Tensor,
    engram_token_map: pl.Tensor, engram_multipliers: pl.Tensor, engram_primes: pl.Tensor, engram_offsets: pl.Tensor,
    engram_payload: pld.DistributedTensor, engram_wkv: pl.Tensor, engram_wkv_scale: pl.Tensor, engram_weight: pl.Tensor,
    hc_attn_fn: pl.Tensor, hc_attn_scale: pl.Tensor, hc_attn_base: pl.Tensor, attn_norm_weight: pl.Tensor, kv_norm_weight: pl.Tensor, attn_sink: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor, qkv_rope_tables: pl.Tensor,
    c2a_index_block_table: pl.Tensor, c1a_index_block_table: pl.Tensor, c2a_compressor_wkv: pl.Tensor, c2a_compressor_wgate: pl.Tensor,
    c1a_compressor_wkv: pl.Tensor, state_block_table: pl.Tensor, compressor_norm_weight: pl.Tensor,
    index_wk: pl.Tensor, index_norm_weight: pl.Tensor, index_weights_proj: pl.Tensor,
    hc_ffn_fn: pl.Tensor, hc_ffn_scale: pl.Tensor, hc_ffn_base: pl.Tensor, ffn_norm_weight: pl.Tensor, gate_weight: pl.Tensor, correction_bias: pl.Tensor,
    routed_w1: pl.Tensor, routed_w1_scale: pl.Tensor, routed_w2: pl.Tensor, routed_w2_scale: pl.Tensor, routed_w3: pl.Tensor, routed_w3_scale: pl.Tensor,
    shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor, shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor, shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor,
    local_moe_tokens: pl.Scalar[pl.INT32], attention_count: pl.Scalar[pl.INT32], group_rows: pl.Scalar[pl.INT32],
    final_norm_weight: pl.Tensor, lm_head_weight: pl.Tensor,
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
    target_hidden_padded: pl.Tensor, target_sampled_ids: pl.Tensor, accepted_ids: pl.Tensor, accepted_counts: pl.Tensor,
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
    """Preserve the packed Engram ABI for EPLB compositions."""
    _decode_fwd_dspark_body_impl(
        slot_ids, generations, wqkv, wqkv_indexed, draft_wqkv, target_embedding_weight, target_window_table,
        target_c2a_table, target_c1a_table, engram_token_map, engram_multipliers, engram_primes, engram_offsets,
        engram_payload, slot_ids, slot_ids, slot_ids, slot_ids, False, engram_wkv, engram_wkv_scale,
        engram_weight, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, kv_norm_weight, attn_sink, wo_a,
        wo_a_scale, wo_b, wo_b_scale, qkv_rope_tables, c2a_index_block_table, c1a_index_block_table,
        c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv, state_block_table, compressor_norm_weight,
        index_wk, index_norm_weight, index_weights_proj, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight,
        gate_weight, correction_bias, routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3,
        routed_w3_scale, shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
        local_moe_tokens, attention_count, group_rows, final_norm_weight, lm_head_weight, sampling_temperatures,
        sampling_top_ps, sampling_seeds, draft_table, draft_rope_table, draft_main_proj_weight,
        draft_main_proj_scale, draft_main_norm_weight, draft_embedding_weight, draft_hc_attn_fn,
        draft_hc_attn_scale, draft_hc_attn_base, draft_attn_norm_weight, draft_wkv, draft_wkv_scale,
        draft_kv_norm_weight, draft_attn_sink, draft_wo_a, draft_wo_a_scale, draft_wo_b, draft_wo_b_scale,
        draft_hc_ffn_fn, draft_hc_ffn_scale, draft_hc_ffn_base, draft_ffn_norm_weight, draft_gate_weight,
        draft_correction_bias, draft_routed_w1, draft_routed_w1_scale, draft_routed_w2, draft_routed_w2_scale,
        draft_routed_w3, draft_routed_w3_scale, draft_shared_w1, draft_shared_w1_scale, draft_shared_w2,
        draft_shared_w2_scale, draft_shared_w3, draft_shared_w3_scale, markov_final_norm_weight,
        markov_lm_head_weight, markov_markov_w1, markov_markov_w2, markov_confidence_weight,
        target_fwd_moe_workspace, draft_moe_workspace, markov_hidden_window, markov_hidden_done,
        markov_logits_window, markov_logits_done, sampling_hidden_window, sampling_hidden_done,
        sampling_logits_window, sampling_logits_done, state_tokens, state_meta, mtp_token_ids_pool,
        mtp_confidence_pool, mtp_logprobs_index_pool, mtp_logprobs_pool, window_cache_pool, compressed_cache_pool,
        index_cache_pool, index_cache_scale_pool, state_cache_pool, draft_window_cache, active_widths, x_hc,
        pre_mix, position_ids, request_ids, window_slots, window_indices, c2a_slots, c1a_slots, query_starts,
        target_hidden_padded, target_sampled_ids, accepted_ids, accepted_counts, num_sampled, last_sampled,
        anchor_ids, first_query_positions, context_slots, context_rope_cos, context_rope_sin, query_rope_cos,
        query_rope_sin, draft_head_hidden, draft_ids, confidences, committed, rank, eplb_l2p, eplb_rc,
        draft_eplb_l2p, draft_eplb_rc, forced_accept_counts, use_eplb=use_eplb,
        use_accept_control=use_accept_control,
    )


@pl.jit.inline(auto_scope=False)
def _decode_fwd_dspark_body_impl(
    slot_ids: pl.Tensor, generations: pl.Tensor, wqkv: pl.Tensor, wqkv_indexed: pl.Tensor, draft_wqkv: pl.Tensor,
    target_embedding_weight: pl.Tensor, target_window_table: pl.Tensor, target_c2a_table: pl.Tensor, target_c1a_table: pl.Tensor,
    engram_token_map: pl.Tensor, engram_multipliers: pl.Tensor, engram_primes: pl.Tensor, engram_offsets: pl.Tensor,
    engram_window_payload: pld.DistributedTensor,
    engram_scales: pl.Tensor, engram_payload: pl.Tensor,
    engram_scales_layer14: pl.Tensor, engram_payload_layer14: pl.Tensor, native_engram: pl.constexpr,
    engram_wkv: pl.Tensor, engram_wkv_scale: pl.Tensor, engram_weight: pl.Tensor,
    hc_attn_fn: pl.Tensor, hc_attn_scale: pl.Tensor, hc_attn_base: pl.Tensor, attn_norm_weight: pl.Tensor, kv_norm_weight: pl.Tensor, attn_sink: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor, qkv_rope_tables: pl.Tensor,
    c2a_index_block_table: pl.Tensor, c1a_index_block_table: pl.Tensor, c2a_compressor_wkv: pl.Tensor, c2a_compressor_wgate: pl.Tensor,
    c1a_compressor_wkv: pl.Tensor, state_block_table: pl.Tensor, compressor_norm_weight: pl.Tensor,
    index_wk: pl.Tensor, index_norm_weight: pl.Tensor, index_weights_proj: pl.Tensor,
    hc_ffn_fn: pl.Tensor, hc_ffn_scale: pl.Tensor, hc_ffn_base: pl.Tensor, ffn_norm_weight: pl.Tensor, gate_weight: pl.Tensor, correction_bias: pl.Tensor,
    routed_w1: pl.Tensor, routed_w1_scale: pl.Tensor, routed_w2: pl.Tensor, routed_w2_scale: pl.Tensor, routed_w3: pl.Tensor, routed_w3_scale: pl.Tensor,
    shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor, shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor, shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor,
    local_moe_tokens: pl.Scalar[pl.INT32], attention_count: pl.Scalar[pl.INT32], group_rows: pl.Scalar[pl.INT32],
    final_norm_weight: pl.Tensor, lm_head_weight: pl.Tensor,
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
    target_hidden_padded: pl.Tensor, target_sampled_ids: pl.Tensor, accepted_ids: pl.Tensor, accepted_counts: pl.Tensor,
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
    submitted_rows = pl.max(0, pl.min(attention_count, TARGET_ROWS))
    submitted_requests = (submitted_rows + ROWS - 1) // ROWS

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
    output_requests = pl.tensor.dim(draft_head_hidden, 0)
    output_rows = output_requests * MARKOV_DSPARK_QUERY_WIDTH
    markov_flat_hidden = pl.reshape(draft_head_hidden, [output_rows, D])
    markov_normalized = pl.create_tensor([markov_rows, D], dtype=pl.BF16)
    hc_head_norm_store(
        markov_hidden, markov_pre_mix, markov_final_norm_weight,
        markov_normalized, markov_flat_hidden, markov_rows, worker_limit=64,
    )
    group_requests = (pl.min(group_rows, TARGET_ROWS) + ROWS - 1) // ROWS
    # Round only the live work. Both TP windows keep their original capacity.
    markov_panel_rows = (
        (group_requests * MARKOV_DSPARK_QUERY_WIDTH + DECODE_HEAD_ALIGNMENT - 1)
        // DECODE_HEAD_ALIGNMENT * DECODE_HEAD_ALIGNMENT
    )
    markov_logits = pl.create_tensor([(DECODE_BATCH * MARKOV_DSPARK_QUERY_WIDTH + 15) // 16 * 16, MARKOV_VOCAB], dtype=pl.FP32)
    compact_logits = markov_logits[:MARKOV_COMPACT_ROWS, :]
    if markov_panel_rows < MARKOV_COMPACT_ROWS:
        compact_logits = pad_logits(compact_logits, markov_panel_rows, MARKOV_COMPACT_ROWS, ordered=False)
    lm_head(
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

    engram_ids = dspark_engram_hash(
        state_tokens, state_meta, slot_ids, active_widths,
        engram_token_map, engram_multipliers, engram_primes, engram_offsets,
        ROWS, TARGET_ROWS, PADDED_ROWS, STATE_OPS_STATE_TOKEN_WIDTH, STATE_ENGRAM_HISTORY_START,
    )

    # Verify the draft block with the target model.
    local_target_hidden_padded = pl.create_tensor([PADDED_ROWS, TARGET_FWD_DSPARK_MAIN_IN], dtype=pl.BF16)
    qkv_rope_tables.bind_dynamic(1, TARGET_FWD_ROPE_ROWS_DYN)
    window_cache_pool.bind_dynamic(0, TARGET_FWD_FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, TARGET_FWD_FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, TARGET_FWD_FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, TARGET_FWD_FWD_INDEX_BLOCKS_DYN)
    c2a_index_block_table.bind_dynamic(0, TARGET_FWD_B_DYN)
    c2a_index_block_table.bind_dynamic(1, TARGET_FWD_FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(0, TARGET_FWD_B_DYN)
    c1a_index_block_table.bind_dynamic(1, TARGET_FWD_FWD_C1A_TABLE_DYN)
    state_block_table.bind_dynamic(0, TARGET_FWD_B_DYN)
    state_cache_pool.bind_dynamic(0, TARGET_FWD_FWD_STATE_BLOCKS_DYN)
    draft_table.bind_dynamic(2, STATE_OPS_TABLE_DYN)
    draft_rope_table.bind_dynamic(0, STATE_OPS_ROPE_ROWS_DYN)
    _decode_fwd_impl(
        engram_ids, engram_window_payload,
        engram_scales, engram_payload, engram_scales_layer14, engram_payload_layer14, native_engram,
        engram_wkv, engram_wkv_scale, engram_weight,
        wqkv, wqkv_indexed,
        local_x_hc, local_pre_mix, local_target_hidden_padded, hc_attn_fn,
        hc_attn_scale, hc_attn_base, attn_norm_weight,
        kv_norm_weight,
        attn_sink, wo_a, wo_a_scale, wo_b,
        qkv_rope_tables, local_window_slots, local_window_indices,
        window_cache_pool, compressed_cache_pool, local_request_ids, local_position_ids,
        index_cache_pool, index_cache_scale_pool, c2a_index_block_table, c1a_index_block_table,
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
    # Only the live MoE rows were captured by the target layers.
    captured_rows = pl.cast(pl.max(0, pl.min(local_moe_tokens, PADDED_ROWS)), pl.INT32)
    decode_publish(
        local_x_hc, local_pre_mix, local_target_hidden_padded, captured_rows,
        local_position_ids, local_request_ids, local_window_slots, local_window_indices,
        local_c2a_slots, local_c1a_slots, local_query_starts,
        x_hc, pre_mix, target_hidden_padded,
        position_ids, request_ids, window_slots, window_indices, c2a_slots, c1a_slots, query_starts,
    )
    head_rows = (
        (pl.min(group_rows, TARGET_ROWS) + DECODE_HEAD_ALIGNMENT - 1)
        // DECODE_HEAD_ALIGNMENT * DECODE_HEAD_ALIGNMENT
    )
    sample_hidden = local_x_hc[:head_rows, :, :]
    sample_pre_mix = local_pre_mix[:head_rows, :]
    sample_normalized = pl.create_tensor([head_rows, D], dtype=pl.BF16)
    hc_head_norm(sample_hidden, sample_pre_mix, final_norm_weight, sample_normalized, worker_limit=64)
    sample_logits_buf = pl.create_tensor([PADDED_ROWS, VOCAB], dtype=pl.FP32)
    sample_logits = sample_logits_buf[:TARGET_ROWS, :]
    if head_rows < TARGET_ROWS:
        sample_logits = pad_logits(sample_logits, head_rows, TARGET_ROWS, ordered=False)
    lm_head(
        sample_normalized, lm_head_weight, sample_row_indices, sample_logits_buf[:head_rows, :],
        sampling_hidden_window, sampling_hidden_done, sampling_logits_window, sampling_logits_done,
        rank, PADDED_ROWS,
    )
    sample_overlap_end = pl.min(head_rows, TARGET_ROWS)
    if submitted_rows < sample_overlap_end:
        sample_logits = pad_logits(sample_logits, submitted_rows, sample_overlap_end, ordered=True)
    dspark_rejection_sample(
        sample_logits, proposals, active_widths, sampling_temperatures, sampling_top_ps,
        sampling_seeds, local_sampling_positions, mtp_token_ids_pool,
        mtp_logprobs_index_pool, mtp_logprobs_pool, target_sampled_ids,
        # LM head expansion and zero padding both leave the low two bytes clear.
        lm_head_logits=True,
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
    decode_dspark_kv(
        target_hidden, draft_main_proj_weight, draft_main_proj_scale, draft_main_norm_weight,
        submitted_rows, context_slots, context_rope_cos, context_rope_sin,
        draft_wkv, draft_wkv_scale, draft_kv_norm_weight, draft_window_cache,
        DRAFT_WEIGHT_BANK_SIZE,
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
def l2_decode_fwd_dspark(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    wqkv: pl.Tensor[[TARGET_FWD_QKV_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    wqkv_indexed: pl.Tensor[[TARGET_FWD_INDEX_SOURCE_COUNT, NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    draft_wqkv: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    target_embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    target_window_table: pl.Tensor[[DECODE_BATCH, WINDOW_TABLE_DYN], pl.INT32],
    target_c2a_table: pl.Tensor[[DECODE_BATCH, FWD_C2A_TABLE_DYN], pl.INT32],
    target_c1a_table: pl.Tensor[[DECODE_BATCH, FWD_C1A_TABLE_DYN], pl.INT32],
    engram_token_map: pl.Tensor[[VOCAB], pl.INT32],
    engram_multipliers: pl.Tensor[[2, ENGRAM_HISTORY + 1], pl.INT64],
    engram_primes: pl.Tensor[[2, TARGET_FWD_N_HASH_COLS], pl.INT32],
    engram_offsets: pl.Tensor[[2, TARGET_FWD_N_HASH_COLS], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * TARGET_FWD_ENGRAM_SHARD_ROWS, TARGET_FWD_ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Tensor[[2, TARGET_FWD_ENGRAM_K, TARGET_FWD_ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (TARGET_FWD_ENGRAM_K // 32), TARGET_FWD_ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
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
    group_rows: pl.Scalar[pl.INT32],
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
    target_fwd_moe_workspace: pld.DistributedTensor,
    draft_moe_workspace: pld.DistributedTensor,
    markov_hidden_window: pld.DistributedTensor[[MARKOV_GROUP_LOGIT_ROWS, D], pl.BF16],
    markov_hidden_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    markov_logits_window: pld.DistributedTensor[[MARKOV_MAX_LOGIT_ROWS, MARKOV_VOCAB], pl.BF16],
    markov_logits_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    sampling_hidden_window: pld.DistributedTensor[[TARGET_FWD_GROUP_LOGIT_ROWS, D], pl.BF16],
    sampling_hidden_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    sampling_logits_window: pld.DistributedTensor[[TARGET_FWD_MAX_LOGIT_ROWS, TARGET_FWD_VOCAB], pl.BF16],
    sampling_logits_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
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
    _decode_fwd_dspark_body(
        slot_ids, generations, wqkv, wqkv_indexed, draft_wqkv,
        target_embedding_weight, target_window_table, target_c2a_table, target_c1a_table,
        engram_token_map, engram_multipliers, engram_primes, engram_offsets,
        engram_payload,
        engram_wkv, engram_wkv_scale, engram_weight,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, kv_norm_weight, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale, qkv_rope_tables,
        c2a_index_block_table, c1a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate,
        c1a_compressor_wkv, state_block_table, compressor_norm_weight,
        index_wk, index_norm_weight, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias,
        routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
        shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
        local_moe_tokens, attention_count, group_rows, final_norm_weight, lm_head_weight,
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
        target_hidden_padded, target_sampled_ids, accepted_ids, accepted_counts,
        num_sampled, last_sampled, anchor_ids, first_query_positions,
        context_slots, context_rope_cos, context_rope_sin, query_rope_cos, query_rope_sin,
        draft_head_hidden, draft_ids, confidences, committed,
        rank,
        slot_ids, slot_ids, slot_ids, slot_ids, slot_ids,
        use_eplb=False, use_accept_control=False,
    )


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
    engram_token_map: pl.Tensor[[VOCAB], pl.INT32],
    engram_multipliers: pl.Tensor[[2, ENGRAM_HISTORY + 1], pl.INT64],
    engram_primes: pl.Tensor[[2, TARGET_FWD_N_HASH_COLS], pl.INT32],
    engram_offsets: pl.Tensor[[2, TARGET_FWD_N_HASH_COLS], pl.INT32],
    engram_scales: pl.Tensor[[ENGRAM_ROWS_1, 8], pl.UINT8],
    engram_payload: pl.Tensor[[ENGRAM_ROWS_1, 256], pl.UINT8],
    engram_scales_layer14: pl.Tensor[[ENGRAM_ROWS_14, 8], pl.UINT8],
    engram_payload_layer14: pl.Tensor[[ENGRAM_ROWS_14, 256], pl.UINT8],
    engram_wkv: pl.Tensor[[2, TARGET_FWD_ENGRAM_K, TARGET_FWD_ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (TARGET_FWD_ENGRAM_K // 32), TARGET_FWD_ENGRAM_WEIGHT_N], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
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
    """Bind rank-local launch counts and separate native Engram tables for the TP1 KERNEL ABI."""
    pl.static_assert(EP_SIZE == 8 and LM_HEAD_TP_SIZE == 1 and TARGET_ROWS == 64, "Expected EP8 TP1 and 64 rows")
    pl.static_assert(TARGET_FWD_WEIGHT_BANK_SIZE == 40 and DRAFT_WEIGHT_BANK_SIZE == 3, "Expected full banks")
    pl.static_assert(TARGET_FWD_N_LOCAL_EXPERTS == 48 and DRAFT_N_LOCAL_EXPERTS == 16, "Expected EP8 weights")
    # The inline native branch erases the two unused window operands. Keep
    # their distributed kind distinct from the four local table tensors.
    _decode_fwd_dspark_body_impl(
        slot_ids, generations, wqkv, wqkv_indexed, draft_wqkv,
        target_embedding_weight, target_window_table, target_c2a_table, target_c1a_table,
        engram_token_map, engram_multipliers, engram_primes, engram_offsets,
        target_fwd_moe_workspace,
        engram_scales, engram_payload, engram_scales_layer14, engram_payload_layer14, True,
        engram_wkv, engram_wkv_scale, engram_weight,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight, kv_norm_weight, attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale, qkv_rope_tables,
        c2a_index_block_table, c1a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate,
        c1a_compressor_wkv, state_block_table, compressor_norm_weight,
        index_wk, index_norm_weight, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias,
        routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
        shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
        local_moe_tokens, attention_count, pl.max(1, pl.min(attention_count, TARGET_ROWS)), final_norm_weight, lm_head_weight,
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
        target_hidden_padded, target_sampled_ids, accepted_ids, accepted_counts,
        num_sampled, last_sampled, anchor_ids, first_query_positions,
        context_slots, context_rope_cos, context_rope_sin, query_rope_cos, query_rope_sin,
        draft_head_hidden, draft_ids, confidences, committed,
        rank,
        slot_ids, slot_ids, slot_ids, slot_ids, slot_ids,
        use_eplb=False, use_accept_control=False,
    )


@pl.jit.host
def l3_decode_fwd_dspark(
    slot_ids: pl.Tensor[[EP_SIZE, DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[EP_SIZE, DECODE_BATCH], pl.INT32],
    wqkv: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_QKV_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8]],
    wqkv_indexed: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_INDEX_SOURCE_COUNT, NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8]],
    draft_wqkv: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8]],
    target_embedding_weight: pl.Array[EP_SIZE, pl.Tensor[[VOCAB_DYN, D], pl.BF16]],
    target_window_table: pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH, WINDOW_TABLE_DYN], pl.INT32]],
    target_c2a_table: pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH, FWD_C2A_TABLE_DYN], pl.INT32]],
    target_c1a_table: pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH, FWD_C1A_TABLE_DYN], pl.INT32]],
    engram_token_map: pl.Array[EP_SIZE, pl.Tensor[[VOCAB], pl.INT32]],
    engram_multipliers: pl.Array[EP_SIZE, pl.Tensor[[2, ENGRAM_HISTORY + 1], pl.INT64]],
    engram_primes: pl.Array[EP_SIZE, pl.Tensor[[2, TARGET_FWD_N_HASH_COLS], pl.INT32]],
    engram_offsets: pl.Array[EP_SIZE, pl.Tensor[[2, TARGET_FWD_N_HASH_COLS], pl.INT32]],
    engram_payload: pld.DistributedTensor[[2 * TARGET_FWD_ENGRAM_SHARD_ROWS, TARGET_FWD_ENGRAM_ROW_BYTES], pl.UINT8],
    engram_wkv: pl.Array[EP_SIZE, pl.Tensor[[2, TARGET_FWD_ENGRAM_K, TARGET_FWD_ENGRAM_WEIGHT_N], pl.FP8E4M3FN]],
    engram_wkv_scale: pl.Array[EP_SIZE, pl.Tensor[[2 * (TARGET_FWD_ENGRAM_K // 32), TARGET_FWD_ENGRAM_WEIGHT_N], pl.FP8E8M0]],
    engram_weight: pl.Array[EP_SIZE, pl.Tensor[[2, HC_MULT, D], pl.FP32]],
    hc_attn_fn: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_MIX_HC, TARGET_FWD_HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_attn_base: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_MIX_HC], pl.FP32]],
    attn_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * D], pl.BF16]],
    kv_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_LOCAL_H], pl.FP32]],
    wo_a: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_LOCAL_O_GROUPS, TARGET_FWD_O_LORA, TARGET_FWD_O_GROUP_IN], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_LOCAL_O_GROUPS, TARGET_FWD_O_GROUP_IN // 64, TARGET_FWD_O_LORA], pl.INT16]],
    wo_b: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE, D, TARGET_FWD_LOCAL_O_WIDTH], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (TARGET_FWD_LOCAL_O_WIDTH // 64), D], pl.INT16]],
    qkv_rope_tables: pl.Array[EP_SIZE, pl.Tensor[[2, TARGET_FWD_ROPE_ROWS_DYN, TARGET_FWD_ROPE_DIM], pl.FP32]],
    c2a_index_block_table: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_B_DYN, TARGET_FWD_FWD_C2A_TABLE_DYN], pl.INT32]],
    c1a_index_block_table: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_B_DYN, TARGET_FWD_FWD_C1A_TABLE_DYN], pl.INT32]],
    c2a_compressor_wkv: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_C2A_SOURCE_COUNT, D, TARGET_FWD_HEAD_DIM], pl.BF16]],
    c2a_compressor_wgate: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_C2A_SOURCE_COUNT, D, TARGET_FWD_HEAD_DIM], pl.BF16]],
    c1a_compressor_wkv: pl.Array[EP_SIZE, pl.Tensor[[D, TARGET_FWD_HEAD_DIM], pl.BF16]],
    state_block_table: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_B_DYN, 1], pl.INT32]],
    compressor_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_KV_SOURCE_COUNT * TARGET_FWD_HEAD_DIM], pl.BF16]],
    index_wk: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_INDEX_SOURCE_COUNT, TARGET_FWD_HEAD_DIM, TARGET_FWD_INDEX_DIM], pl.BF16]],
    index_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_INDEX_SOURCE_COUNT * TARGET_FWD_INDEX_DIM], pl.BF16]],
    index_weights_proj: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_INDEX_SOURCE_COUNT, D, TARGET_FWD_INDEX_H], pl.BF16]],
    hc_ffn_fn: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_MIX_HC, TARGET_FWD_HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_ffn_base: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_MIX_HC], pl.FP32]],
    ffn_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * D], pl.BF16]],
    gate_weight: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_N_EXPERTS], pl.FP32]],
    routed_w1: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_N_LOCAL_EXPERTS, TARGET_FWD_W1_DEVICE_ROWS, TARGET_FWD_WEIGHT_PANEL_BYTES], pl.UINT8]],
    routed_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (TARGET_FWD_N_LOCAL_EXPERTS * (D // TARGET_FWD_MX_GROUP)), TARGET_FWD_MOE_INTER], pl.FP8E8M0]],
    routed_w2: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_N_LOCAL_EXPERTS, TARGET_FWD_W2_DEVICE_ROWS, TARGET_FWD_WEIGHT_PANEL_BYTES], pl.UINT8]],
    routed_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (TARGET_FWD_N_LOCAL_EXPERTS * (TARGET_FWD_MOE_INTER // TARGET_FWD_MX_GROUP)), D], pl.FP8E8M0]],
    routed_w3: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * TARGET_FWD_N_LOCAL_EXPERTS, TARGET_FWD_W3_DEVICE_ROWS, TARGET_FWD_WEIGHT_PANEL_BYTES], pl.UINT8]],
    routed_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (TARGET_FWD_N_LOCAL_EXPERTS * (D // TARGET_FWD_MX_GROUP)), TARGET_FWD_MOE_INTER], pl.FP8E8M0]],
    shared_w1: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE, D, TARGET_FWD_MOE_INTER], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (D // TARGET_FWD_MX_GROUP), TARGET_FWD_MOE_INTER], pl.FP8E8M0]],
    shared_w2: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE, TARGET_FWD_MOE_INTER, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (TARGET_FWD_MOE_INTER // TARGET_FWD_MX_GROUP), D], pl.FP8E8M0]],
    shared_w3: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE, D, TARGET_FWD_MOE_INTER], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_WEIGHT_BANK_SIZE * (D // TARGET_FWD_MX_GROUP), TARGET_FWD_MOE_INTER], pl.FP8E8M0]],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    final_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    lm_head_weight: pl.Array[EP_SIZE, pl.Tensor[[D, TARGET_FWD_VOCAB_PER_TP], pl.BF16]],
    sampling_temperatures: pl.Tensor[[EP_SIZE, DECODE_BATCH], pl.FP32],
    sampling_top_ps: pl.Tensor[[EP_SIZE, DECODE_BATCH], pl.FP32],
    sampling_seeds: pl.Tensor[[EP_SIZE, DECODE_BATCH], pl.INT64],
    draft_table: pl.Array[EP_SIZE, pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH, STATE_OPS_TABLE_DYN], pl.INT32]],
    draft_rope_table: pl.Array[EP_SIZE, pl.Tensor[[STATE_OPS_ROPE_ROWS_DYN, 2 * STATE_OPS_ROPE_HALF], pl.FP32]],
    draft_main_proj_weight: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[D, DRAFT_MAIN_IN], pl.FP8E4M3FN]],
    draft_main_proj_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_MAIN_IN // DRAFT_MX_GROUP, D], pl.FP8E8M0]],
    draft_main_norm_weight: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[D], pl.BF16]],
    draft_embedding_weight: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_VOCAB, D], pl.BF16]],
    draft_hc_attn_fn: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MIX_HC, DRAFT_HC_DIM], pl.FP32]],
    draft_hc_attn_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32]],
    draft_hc_attn_base: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MIX_HC], pl.FP32]],
    draft_attn_norm_weight: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16]],
    draft_wkv: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, DRAFT_HEAD_DIM], pl.FP8E4M3FN]],
    draft_wkv_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // DRAFT_MX_GROUP, DRAFT_HEAD_DIM], pl.FP8E8M0]],
    draft_kv_norm_weight: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_HEAD_DIM], pl.BF16]],
    draft_attn_sink: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_LOCAL_H], pl.FP32]],
    draft_wo_a: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_LOCAL_O_GROUPS, DRAFT_O_LORA, DRAFT_O_GROUP_IN], pl.FP8E4M3FN]],
    draft_wo_a_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_LOCAL_O_GROUPS, DRAFT_O_GROUP_IN // 64, DRAFT_O_LORA], pl.INT16]],
    draft_wo_b: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, DRAFT_LOCAL_O_WIDTH], pl.FP8E4M3FN]],
    draft_wo_b_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_LOCAL_O_WIDTH // 64, D], pl.INT16]],
    draft_hc_ffn_fn: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MIX_HC, DRAFT_HC_DIM], pl.FP32]],
    draft_hc_ffn_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32]],
    draft_hc_ffn_base: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MIX_HC], pl.FP32]],
    draft_ffn_norm_weight: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16]],
    draft_gate_weight: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_EXPERTS, D], pl.BF16]],
    draft_correction_bias: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_EXPERTS], pl.FP32]],
    draft_routed_w1: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS, DRAFT_W1_DEVICE_ROWS, DRAFT_WEIGHT_PANEL_BYTES], pl.UINT8]],
    draft_routed_w1_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS * (D // DRAFT_MX_GROUP), DRAFT_MOE_INTER], pl.FP8E8M0]],
    draft_routed_w2: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS, DRAFT_W2_DEVICE_ROWS, DRAFT_WEIGHT_PANEL_BYTES], pl.UINT8]],
    draft_routed_w2_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS * (DRAFT_MOE_INTER // DRAFT_MX_GROUP), D], pl.FP8E8M0]],
    draft_routed_w3: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS, DRAFT_W3_DEVICE_ROWS, DRAFT_WEIGHT_PANEL_BYTES], pl.UINT8]],
    draft_routed_w3_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_N_LOCAL_EXPERTS * (D // DRAFT_MX_GROUP), DRAFT_MOE_INTER], pl.FP8E8M0]],
    draft_shared_w1: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, DRAFT_MOE_INTER], pl.FP8E4M3FN]],
    draft_shared_w1_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // DRAFT_MX_GROUP, DRAFT_MOE_INTER], pl.FP8E8M0]],
    draft_shared_w2: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MOE_INTER, D], pl.FP8E4M3FN]],
    draft_shared_w2_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_MOE_INTER // DRAFT_MX_GROUP, D], pl.FP8E8M0]],
    draft_shared_w3: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, DRAFT_MOE_INTER], pl.FP8E4M3FN]],
    draft_shared_w3_scale: pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // DRAFT_MX_GROUP, DRAFT_MOE_INTER], pl.FP8E8M0]],
    markov_final_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    markov_lm_head_weight: pl.Array[EP_SIZE, pl.Tensor[[D, MARKOV_VOCAB_PER_TP], pl.BF16]],
    markov_markov_w1: pl.Array[EP_SIZE, pl.Tensor[[MARKOV_VOCAB, MARKOV_MARKOV_RANK], pl.BF16]],
    markov_markov_w2: pl.Array[EP_SIZE, pl.Tensor[[MARKOV_VOCAB, MARKOV_MARKOV_RANK], pl.BF16]],
    markov_confidence_weight: pl.Array[EP_SIZE, pl.Tensor[[1, D + MARKOV_MARKOV_RANK], pl.BF16]],
    state_tokens: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH, STATE_OPS_STATE_TOKEN_WIDTH], pl.INT64]]],
    state_meta: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]]],
    mtp_token_ids_pool: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[POOL_ROWS], pl.INT32]]],
    mtp_confidence_pool: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[POOL_ROWS], pl.FP32]]],
    mtp_logprobs_index_pool: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[POOL_ROWS, COMPACT_K], pl.INT32]]],
    mtp_logprobs_pool: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[POOL_ROWS, COMPACT_K], pl.FP32]]],
    window_cache_pool: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    compressed_cache_pool: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]]],
    index_cache_pool: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, TARGET_FWD_INDEX_DIM // 2], pl.UINT8]]],
    index_cache_scale_pool: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, TARGET_FWD_INDEX_DIM // TARGET_FWD_INDEX_CACHE_GROUP], pl.FP8E8M0]]],
    state_cache_pool: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_FWD_STATE_BLOCKS_DYN, TARGET_FWD_STATE_CAPACITY, TARGET_FWD_STATE_WIDTH], pl.FP32]]],
    draft_window_cache: pl.InOut[pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DSPARK_DRAFT_LAYERS, DRAFT_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    active_widths: pl.Out[pl.Tensor[[EP_SIZE, DECODE_BATCH], pl.INT32]],
    x_hc: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[PADDED_ROWS, HC_MULT, D], pl.BF16]]],
    pre_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[PADDED_ROWS, HC_MULT], pl.FP32]]],
    position_ids: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[PADDED_ROWS], pl.INT32]]],
    request_ids: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[PADDED_ROWS], pl.INT32]]],
    window_slots: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[PADDED_ROWS], pl.INT64]]],
    window_indices: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[PADDED_ROWS, WINDOW], pl.INT32]]],
    c2a_slots: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[PADDED_ROWS], pl.INT64]]],
    c1a_slots: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[PADDED_ROWS], pl.INT64]]],
    query_starts: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH + 1], pl.INT32]]],
    target_hidden_padded: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[TARGET_FWD_T_DYN, TARGET_FWD_DSPARK_MAIN_IN], pl.BF16]]],
    target_sampled_ids: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[TARGET_ROWS, TARGET_FWD_SAMPLED_IDS_PAD], pl.INT32]]],
    accepted_ids: pl.Out[pl.Tensor[[EP_SIZE, DECODE_BATCH, STATE_OPS_ROWS], pl.INT32]],
    accepted_counts: pl.Out[pl.Tensor[[EP_SIZE, DECODE_BATCH], pl.INT32]],
    num_sampled: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT32]]],
    last_sampled: pl.Out[pl.Tensor[[EP_SIZE, DECODE_BATCH], pl.INT64]],
    anchor_ids: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT64]]],
    first_query_positions: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT32]]],
    context_slots: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH * STATE_OPS_ROWS], pl.INT64]]],
    context_rope_cos: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH * STATE_OPS_ROWS, STATE_OPS_ROPE_HALF], pl.FP32]]],
    context_rope_sin: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH * STATE_OPS_ROWS, STATE_OPS_ROPE_HALF], pl.FP32]]],
    query_rope_cos: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH * STATE_OPS_DSPARK_QUERY_WIDTH, STATE_OPS_ROPE_HALF], pl.FP32]]],
    query_rope_sin: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH * STATE_OPS_DSPARK_QUERY_WIDTH, STATE_OPS_ROPE_HALF], pl.FP32]]],
    draft_head_hidden: pl.Out[pl.Array[DRAFT_EP_SIZE, pl.Tensor[[DRAFT_B_DYN, DRAFT_DSPARK_QUERY_WIDTH, D], pl.BF16]]],
    draft_ids: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[MARKOV_B_DYN, MARKOV_DSPARK_QUERY_WIDTH], pl.INT32]]],
    confidences: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[MARKOV_B_DYN, MARKOV_DSPARK_QUERY_WIDTH], pl.FP32]]],
    committed: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT32]]],
):
    """Propose this round, hash its verification rows on device, then verify and publish valid context KV."""
    output_requests = pl.dynamic("DRAFT_B_DYN")
    draft_head_hidden.bind_dynamic(0, output_requests)
    target_fwd_moe_workspace_buffer = pld.alloc_window_buffer([TARGET_MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    draft_moe_workspace_buf = pld.alloc_window_buffer([DRAFT_MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    sample_hidden_buffer = pld.alloc_window_buffer([TARGET_FWD_GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    sample_hidden_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    sample_logits_buffer = pld.alloc_window_buffer([TARGET_FWD_MAX_LOGIT_ROWS, TARGET_FWD_VOCAB], dtype=pl.BF16)
    sample_logits_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    markov_hidden_window_buf = pld.alloc_window_buffer([MARKOV_GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    markov_hidden_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    markov_logits_window_buf = pld.alloc_window_buffer([MARKOV_MAX_LOGIT_ROWS, MARKOV_VOCAB], dtype=pl.BF16)
    markov_logits_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    target_fwd_moe_workspace = pld.window(target_fwd_moe_workspace_buffer, [TARGET_MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    sampling_hidden_window = pld.window(sample_hidden_buffer, [TARGET_FWD_GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    sampling_hidden_done = pld.window(sample_hidden_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    sampling_logits_window = pld.window(sample_logits_buffer, [TARGET_FWD_MAX_LOGIT_ROWS, TARGET_FWD_VOCAB], dtype=pl.BF16)
    sampling_logits_done = pld.window(sample_logits_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    draft_moe_workspace = pld.window(draft_moe_workspace_buf, [DRAFT_MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    markov_hidden_window = pld.window(markov_hidden_window_buf, [MARKOV_GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    markov_hidden_done = pld.window(markov_hidden_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    markov_logits_window = pld.window(markov_logits_window_buf, [MARKOV_MAX_LOGIT_ROWS, MARKOV_VOCAB], dtype=pl.BF16)
    markov_logits_done = pld.window(markov_logits_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)

    # One SPMD submission shares the CHIP scalars and the outer Calendar key.
    first_moe = pl.read(moe_num_tokens, [0])
    first_attention = pl.read(attention_num_tokens, [0])
    uniform = pld.world_size() == EP_SIZE
    for other in pl.unroll(1, EP_SIZE):
        uniform = uniform and pl.read(moe_num_tokens, [other]) == first_moe
        uniform = uniform and pl.read(attention_num_tokens, [other]) == first_attention
    if uniform:
        panel = pl.max(1, first_attention)
        key = pl.cast(first_attention, pl.INT64) * (PADDED_ROWS + 1) + first_moe
        key = key * (PADDED_ROWS + 1) + panel
        key = key * (DECODE_BATCH + 1) + output_requests
        with pld.spmd(EP_SIZE):
            rank = pld.rank_idx()
            l2_decode_fwd_dspark(
                slot_ids[rank], generations[rank],
                wqkv[rank], wqkv_indexed[rank], draft_wqkv[rank],
                target_embedding_weight[rank],
                target_window_table[rank], target_c2a_table[rank], target_c1a_table[rank],
                engram_token_map[rank], engram_multipliers[rank], engram_primes[rank], engram_offsets[rank],
                engram_payload,
                engram_wkv[rank], engram_wkv_scale[rank], engram_weight[rank],
                hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank],
                attn_norm_weight[rank],
                kv_norm_weight[rank], attn_sink[rank], wo_a[rank], wo_a_scale[rank],
                wo_b[rank], wo_b_scale[rank], qkv_rope_tables[rank],
                c2a_index_block_table[rank], c1a_index_block_table[rank], c2a_compressor_wkv[rank], c2a_compressor_wgate[rank],
                c1a_compressor_wkv[rank], state_block_table[rank], compressor_norm_weight[rank],
                index_wk[rank], index_norm_weight[rank],
                index_weights_proj[rank], hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
                ffn_norm_weight[rank], gate_weight[rank], correction_bias[rank], routed_w1[rank],
                routed_w1_scale[rank], routed_w2[rank], routed_w2_scale[rank], routed_w3[rank],
                routed_w3_scale[rank], shared_w1[rank], shared_w1_scale[rank], shared_w2[rank],
                shared_w2_scale[rank], shared_w3[rank], shared_w3_scale[rank],
                first_moe, first_attention, panel, final_norm_weight[rank], lm_head_weight[rank],
                sampling_temperatures[rank], sampling_top_ps[rank],
                sampling_seeds[rank],
                draft_table[rank], draft_rope_table[rank],
                draft_main_proj_weight[rank], draft_main_proj_scale[rank], draft_main_norm_weight[rank], draft_embedding_weight[rank],
                draft_hc_attn_fn[rank], draft_hc_attn_scale[rank], draft_hc_attn_base[rank], draft_attn_norm_weight[rank],
                draft_wkv[rank], draft_wkv_scale[rank], draft_kv_norm_weight[rank],
                draft_attn_sink[rank], draft_wo_a[rank], draft_wo_a_scale[rank], draft_wo_b[rank],
                draft_wo_b_scale[rank], draft_hc_ffn_fn[rank], draft_hc_ffn_scale[rank],
                draft_hc_ffn_base[rank], draft_ffn_norm_weight[rank], draft_gate_weight[rank], draft_correction_bias[rank],
                draft_routed_w1[rank], draft_routed_w1_scale[rank], draft_routed_w2[rank], draft_routed_w2_scale[rank],
                draft_routed_w3[rank], draft_routed_w3_scale[rank], draft_shared_w1[rank], draft_shared_w1_scale[rank],
                draft_shared_w2[rank], draft_shared_w2_scale[rank], draft_shared_w3[rank], draft_shared_w3_scale[rank],
                markov_final_norm_weight[rank], markov_lm_head_weight[rank],
                markov_markov_w1[rank], markov_markov_w2[rank], markov_confidence_weight[rank],
                target_fwd_moe_workspace,
                draft_moe_workspace,
                markov_hidden_window,
                markov_hidden_done, markov_logits_window, markov_logits_done, sampling_hidden_window,
                sampling_hidden_done, sampling_logits_window, sampling_logits_done,
                state_tokens[rank], state_meta[rank],
                mtp_token_ids_pool[rank], mtp_confidence_pool[rank],
                mtp_logprobs_index_pool[rank], mtp_logprobs_pool[rank],
                window_cache_pool[rank], compressed_cache_pool[rank], index_cache_pool[rank], index_cache_scale_pool[rank],
                state_cache_pool[rank],
                draft_window_cache[rank],
                active_widths[rank],
                x_hc[rank],
                pre_mix[rank], position_ids[rank], request_ids[rank], window_slots[rank],
                window_indices[rank], c2a_slots[rank], c1a_slots[rank], query_starts[rank],
                target_hidden_padded[rank],
                target_sampled_ids[rank], accepted_ids[rank],
                accepted_counts[rank], num_sampled[rank],
                last_sampled[rank], anchor_ids[rank], first_query_positions[rank],
                context_slots[rank],
                context_rope_cos[rank], context_rope_sin[rank], query_rope_cos[rank], query_rope_sin[rank],
                draft_head_hidden[rank],
                draft_ids[rank],
                confidences[rank], committed[rank],
                rank,
                outer_calendar_hash=key,
            )
    else:
        # Different counts require per-rank keys and a separate maximum per TP group.
        group_rows = 1
        for rank in pl.range(pld.world_size()):
            local_moe_tokens = pl.read(moe_num_tokens, [rank])
            attention_count = pl.read(attention_num_tokens, [rank])
            if rank % LM_HEAD_TP_SIZE == 0:
                group_rows = pl.max(1, attention_count)
                for peer in pl.unroll(1, LM_HEAD_TP_SIZE):
                    group_rows = pl.max(group_rows, pl.read(attention_num_tokens, [rank + peer]))
            bucket = pl.cast(attention_count, pl.INT64) * (PADDED_ROWS + 1) + local_moe_tokens
            bucket = bucket * (PADDED_ROWS + 1) + group_rows
            bucket = bucket * (DECODE_BATCH + 1) + output_requests
            l2_decode_fwd_dspark(
                slot_ids[rank], generations[rank],
                wqkv[rank], wqkv_indexed[rank], draft_wqkv[rank],
                target_embedding_weight[rank],
                target_window_table[rank], target_c2a_table[rank], target_c1a_table[rank],
                engram_token_map[rank], engram_multipliers[rank], engram_primes[rank], engram_offsets[rank],
                engram_payload,
                engram_wkv[rank], engram_wkv_scale[rank], engram_weight[rank],
                hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank],
                attn_norm_weight[rank],
                kv_norm_weight[rank], attn_sink[rank], wo_a[rank], wo_a_scale[rank],
                wo_b[rank], wo_b_scale[rank], qkv_rope_tables[rank],
                c2a_index_block_table[rank], c1a_index_block_table[rank], c2a_compressor_wkv[rank], c2a_compressor_wgate[rank],
                c1a_compressor_wkv[rank], state_block_table[rank], compressor_norm_weight[rank],
                index_wk[rank], index_norm_weight[rank],
                index_weights_proj[rank], hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
                ffn_norm_weight[rank], gate_weight[rank], correction_bias[rank], routed_w1[rank],
                routed_w1_scale[rank], routed_w2[rank], routed_w2_scale[rank], routed_w3[rank],
                routed_w3_scale[rank], shared_w1[rank], shared_w1_scale[rank], shared_w2[rank],
                shared_w2_scale[rank], shared_w3[rank], shared_w3_scale[rank],
                local_moe_tokens, attention_count, group_rows, final_norm_weight[rank], lm_head_weight[rank],
                sampling_temperatures[rank], sampling_top_ps[rank],
                sampling_seeds[rank],
                draft_table[rank], draft_rope_table[rank],
                draft_main_proj_weight[rank], draft_main_proj_scale[rank], draft_main_norm_weight[rank], draft_embedding_weight[rank],
                draft_hc_attn_fn[rank], draft_hc_attn_scale[rank], draft_hc_attn_base[rank], draft_attn_norm_weight[rank],
                draft_wkv[rank], draft_wkv_scale[rank], draft_kv_norm_weight[rank],
                draft_attn_sink[rank], draft_wo_a[rank], draft_wo_a_scale[rank], draft_wo_b[rank],
                draft_wo_b_scale[rank], draft_hc_ffn_fn[rank], draft_hc_ffn_scale[rank],
                draft_hc_ffn_base[rank], draft_ffn_norm_weight[rank], draft_gate_weight[rank], draft_correction_bias[rank],
                draft_routed_w1[rank], draft_routed_w1_scale[rank], draft_routed_w2[rank], draft_routed_w2_scale[rank],
                draft_routed_w3[rank], draft_routed_w3_scale[rank], draft_shared_w1[rank], draft_shared_w1_scale[rank],
                draft_shared_w2[rank], draft_shared_w2_scale[rank], draft_shared_w3[rank], draft_shared_w3_scale[rank],
                markov_final_norm_weight[rank], markov_lm_head_weight[rank],
                markov_markov_w1[rank], markov_markov_w2[rank], markov_confidence_weight[rank],
                target_fwd_moe_workspace,
                draft_moe_workspace,
                markov_hidden_window,
                markov_hidden_done, markov_logits_window, markov_logits_done, sampling_hidden_window,
                sampling_hidden_done, sampling_logits_window, sampling_logits_done,
                state_tokens[rank], state_meta[rank],
                mtp_token_ids_pool[rank], mtp_confidence_pool[rank],
                mtp_logprobs_index_pool[rank], mtp_logprobs_pool[rank],
                window_cache_pool[rank], compressed_cache_pool[rank], index_cache_pool[rank], index_cache_scale_pool[rank],
                state_cache_pool[rank],
                draft_window_cache[rank],
                active_widths[rank],
                x_hc[rank],
                pre_mix[rank], position_ids[rank], request_ids[rank], window_slots[rank],
                window_indices[rank], c2a_slots[rank], c1a_slots[rank], query_starts[rank],
                target_hidden_padded[rank],
                target_sampled_ids[rank], accepted_ids[rank],
                accepted_counts[rank], num_sampled[rank],
                last_sampled[rank], anchor_ids[rank], first_query_positions[rank],
                context_slots[rank],
                context_rope_cos[rank], context_rope_sin[rank], query_rope_cos[rank], query_rope_sin[rank],
                draft_head_hidden[rank],
                draft_ids[rank],
                confidences[rank], committed[rank],
                rank,
                worker=rank, outer_calendar_hash=bucket,
            )


def _build_fixture_engram_inputs():
    """Generate reproducible Engram hashes across all fixture shards."""
    import torch

    generator = torch.Generator().manual_seed(166)
    shard_rows = TARGET_FWD_ENGRAM_SHARD_ROWS
    primes = (
        67_108_859, 16_777_213, 4_194_301, 1_048_573, 262_139, 65_521, 16_381, 4_093,
        251, 127, 61, 31, 13, 7, 3, 2, 1,
    )
    modulus = next(prime for prime in primes if prime <= shard_rows)
    hash_shape = (2, TARGET_FWD_N_HASH_COLS)
    columns = torch.arange(TARGET_FWD_N_HASH_COLS, dtype=torch.int32)
    # Give each shard the same number of columns per layer.
    owners = torch.stack([columns[torch.randperm(len(columns), generator=generator)] % ENGRAM_GROUP_SIZE for _ in range(2)])
    offsets = torch.randint(shard_rows - modulus + 1, hash_shape, generator=generator, dtype=torch.int32)
    return {
        "engram_token_map": torch.randperm(VOCAB, generator=generator, dtype=torch.int32),
        "engram_multipliers": torch.randint(1, 1 << 31, (2, ENGRAM_HISTORY + 1), generator=generator,
                                            dtype=torch.int64),
        "engram_primes": modulus,
        "engram_offsets": owners * shard_rows + offsets,
    }


def configure_decode_workspace(specs, *, decode_steps, host_step_tensors=()):
    """Set workspace placement on caller-owned DSpark TensorSpecs before preparing a worker.

    Multi-step calls retain rank-sharded workspace allocations between dispatches.
    List a workspace tensor in ``host_step_tensors`` to update its page map or
    inspect its model output on the host at each step. All other bindings,
    including weights, recurrent state, sampling controls and tokens, are preserved.
    """
    workspace_tensors = {
        "target_window_table", "target_c2a_table", "target_c1a_table", "c2a_index_block_table",
        "c1a_index_block_table", "state_block_table", "draft_table",
        "x_hc", "pre_mix", "position_ids", "request_ids", "window_indices", "c2a_slots", "c1a_slots",
        "query_starts", "target_hidden_padded", "anchor_ids", "first_query_positions",
        "context_slots", "context_rope_cos", "context_rope_sin", "query_rope_cos", "query_rope_sin",
        "draft_head_hidden", "confidences", "committed",
    }
    per_step = set(host_step_tensors)
    unknown = per_step - workspace_tensors
    if unknown:
        raise ValueError(f"Unknown DSpark workspace tensors: {sorted(unknown)}")
    if decode_steps > 1:
        for spec in specs:
            if spec.name in workspace_tensors:
                spec.resident = None if spec.name in per_step else "stacked"


def _draft_hc_fixture():
    import torch

    embedding = torch.zeros(D, dtype=torch.bfloat16)
    embedding[:4] = torch.tensor([1.0, -0.5, 0.25, -0.125])
    pre_bias = torch.linspace(-2.0, 0.5, HC_MULT)
    return embedding, pre_bias


def _draft_hc_head_reference():
    import torch

    from hc import golden_hc_collapse, golden_hc_mixes, golden_hc_post

    embedding, bias = _draft_hc_fixture()
    residual = embedding.expand(HC_MULT, D).bfloat16()
    fn = torch.zeros(FLASH.mix_hc, FLASH.hc_dim)
    scale = torch.zeros(3)
    base = torch.zeros(FLASH.mix_hc)
    zero_branch = torch.zeros(D)
    for _ in range(DSPARK_DRAFT_LAYERS):
        base[:HC_MULT] = 0
        _, attn_post, attn_mix = golden_hc_mixes(residual, fn, scale, base)
        residual = golden_hc_post(zero_branch, residual, attn_post, attn_mix)
        base[:HC_MULT] = bias
        pre, moe_post, moe_mix = golden_hc_mixes(residual, fn, scale, base)
        residual = golden_hc_post(zero_branch, residual, moe_post, moe_mix)
    return golden_hc_collapse(residual, pre).bfloat16()


def build_tensor_specs(active_requests=1, *, start_pos=2, decode_steps=1, host_step_tensors=()):
    """Build a recurrent decode fixture.

    For a multi-step run, pass the names of page tables changed by the host or
    intermediate outputs inspected after every step in ``host_step_tensors``.
    The harness can read all final outputs back with ``return_tensors=True``.
    """
    import inspect
    import torch

    from golden import ScalarSpec, TensorSpec
    from pypto.ir.param_info import block_nz_shape

    if not 1 <= active_requests <= DECODE_BATCH:
        raise ValueError(f"active requests must be between 1 and {DECODE_BATCH}")
    if start_pos < 1 or decode_steps < 1:
        raise ValueError("start position and decode steps must be positive")
    headroom = (decode_steps + 1) * ROWS
    if start_pos >= BLOCK_SIZE:
        headroom = max(headroom, BLOCK_SIZE)
    limit = max(64, start_pos + headroom)
    if limit > FLASH.max_position_embeddings:
        raise ValueError(f"fixture position limit {limit} exceeds {FLASH.max_position_embeddings}")
    prefix_pages = (limit + BLOCK_SIZE - 1) // BLOCK_SIZE
    window_pages = min(prefix_pages, (WINDOW + ROWS + BLOCK_SIZE - 2) // BLOCK_SIZE + 1)
    extents = {
        VOCAB_DYN.name: VOCAB,
        WINDOW_TABLE_DYN.name: window_pages,
        state_ops.TABLE_DYN.name: window_pages,
        DRAFT_ORI_BLOCKS_DYN.name: DECODE_BATCH * window_pages,
        TARGET_FWD_FWD_ORI_BLOCKS_DYN.name: target_fwd.N_LAYERS * DECODE_BATCH * window_pages,
        TARGET_FWD_FWD_CMP_BLOCKS_DYN.name: target_fwd.COMPRESSED_SOURCE_UNITS * DECODE_BATCH * prefix_pages,
        TARGET_FWD_FWD_INDEX_BLOCKS_DYN.name: target_fwd.COMPRESSED_SOURCE_UNITS * DECODE_BATCH * prefix_pages,
        FWD_C2A_TABLE_DYN.name: prefix_pages,
        FWD_C1A_TABLE_DYN.name: prefix_pages,
        TARGET_FWD_ROPE_ROWS_DYN.name: limit,
        STATE_OPS_ROPE_ROWS_DYN.name: limit,
    }
    entry = l3_decode_fwd_dspark
    target_specs = {s.name: s for s in target_fwd.build_tensor_specs()}
    window_slots = torch.arange(DECODE_BATCH * window_pages, dtype=torch.int32)
    window_table = window_slots.reshape(1, DECODE_BATCH, window_pages).repeat(EP_SIZE, 1, 1)
    prefix_slots = torch.arange(DECODE_BATCH * prefix_pages, dtype=torch.int32)
    prefix_table = prefix_slots.reshape(1, DECODE_BATCH, prefix_pages).repeat(EP_SIZE, 1, 1)
    target_rope_tables = target_fwd.prepare_decode_rope_tables(limit)
    draft_rope_table = torch.zeros(EP_SIZE, limit, 2 * STATE_OPS_ROPE_HALF, dtype=torch.float32)
    draft_rope_table[..., :STATE_OPS_ROPE_HALF] = 1.0
    # All tokens on a rank share a nonzero row with alternating channel signs.
    target_embedding = torch.arange(1, EP_SIZE + 1, dtype=torch.bfloat16)[:, None, None].expand(-1, 1, D).clone()
    target_embedding[..., 1::2].neg_()
    draft_embedding, draft_pre_bias = _draft_hc_fixture()
    draft_ffn_base = torch.zeros(DRAFT_EP_SIZE, DRAFT_WEIGHT_BANK_SIZE, FLASH.mix_hc)
    draft_ffn_base[..., :HC_MULT] = draft_pre_bias
    initial = {
        "slot_ids": -1,
        **{k: v.unsqueeze(0).expand(EP_SIZE, *v.shape).contiguous() if torch.is_tensor(v) else v
           for k, v in _build_fixture_engram_inputs().items()},
        "target_window_table": window_table,
        "target_c2a_table": prefix_table,
        "target_c1a_table": prefix_table,
        "c2a_index_block_table": prefix_table,
        "c1a_index_block_table": prefix_table,
        "draft_table": window_table[:, None].repeat(1, DSPARK_DRAFT_LAYERS, 1, 1),
        "index_cache_pool": 0x21,
        "index_cache_scale_pool": 1.0,
        "qkv_rope_tables": target_rope_tables.unsqueeze(0).repeat(EP_SIZE, 1, 1, 1),
        "draft_rope_table": draft_rope_table,
        "target_embedding_weight": lambda: target_embedding.expand(-1, VOCAB, -1).contiguous(),
        "draft_embedding_weight": lambda: draft_embedding.expand(DRAFT_EP_SIZE, DRAFT_VOCAB, D).contiguous(),
        "draft_hc_ffn_base": draft_ffn_base,
        "draft_main_norm_weight": 1.0,
        "markov_final_norm_weight": 1.0,
        "final_norm_weight": 1.0,
        # Full-vocabulary stochastic sampling with forced TopK=1024.
        "sampling_temperatures": 0.3,
        "sampling_top_ps": 0.95,
        "lm_head_weight": 0.0,
        "markov_markov_w2": 0.0,
        "sampling_seeds": torch.arange(DECODE_BATCH, dtype=torch.int64).repeat(EP_SIZE, 1),
        "attention_num_tokens": active_requests * ROWS,
        "moe_num_tokens": active_requests * ROWS,
    }
    aliases = {
        "markov_lm_head_weight": "lm_head_weight",
    }
    specs = {}
    scalars = {}
    for name, param in inspect.signature(entry._func).parameters.items():
        if name == "engram_payload":
            continue
        ann, dims = forward_tensor_annotation(param.annotation)
        if dims is None:
            scalars[name] = 1
            continue
        if name in aliases:
            source = specs[aliases[name]]
            specs[name] = TensorSpec(name, source.shape, source.dtype, init_value=source.init_value)
            continue
        shape = [
            extents[d.name] if hasattr(d, "name") and d.name in extents else target_fwd._fixture_extent(d)
            for d in dims
        ]
        dtype = target_fwd._torch_dtype(ann.dtype)
        if ann.layout == pl.NZ:
            shape = block_nz_shape(shape, dtype)
        base = target_specs.get(name)
        value = initial.get(name, base.init_value if base is not None else None)
        if name in ("draft_window_cache", "window_cache_pool", "compressed_cache_pool"):
            def cache_init(shape=tuple(shape), compressed=(name == "compressed_cache_pool")):
                storage = torch.full(shape, 0x21 if compressed else 0x20, dtype=torch.uint8)
                _, factors = unpack_quantized_cache(storage, compressed)
                factors.fill_(1.0)
                return storage

            value = cache_init
        if name == "draft_wqkv":
            value = lambda shape=shape: zero_qkv_proj_weights(shape)
        if value is None and name in ("wo_a_scale", "wo_b_scale", "draft_wo_a_scale", "draft_wo_b_scale"):
            value = 0x7F7F
        if value is None and dtype == torch.float8_e8m0fnu:
            value = 1.0
        prefix = "draft_" if name.startswith("draft_") else ""
        packed = draft.PACK_ROUTED_WEIGHTS if prefix else target_fwd.PACK_ROUTED_WEIGHTS
        local_experts = draft.N_LOCAL_EXPERTS if prefix else target_fwd.N_LOCAL_EXPERTS
        specs[name] = forward_routed_weight_spec(
            name, shape, dtype, value, packed, prefix, local_experts=local_experts, sparse_zero_routed=True,
        )

    # MegaMoE already supplies resident specs for its packed weights. Upload
    # the remaining fixed, rank-stacked inputs once per prepared worker too.
    layer_weights = {
        "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_weight",
        "wqkv", "kv_norm_weight", "attn_sink",
        "wo_a", "wo_a_scale", "wo_b", "wo_b_scale",
        "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm_weight",
        "gate_weight", "correction_bias", "shared_w1_scale", "shared_w2_scale", "shared_w3_scale",
    }
    resident_tensors = layer_weights | {f"draft_{name}" for name in layer_weights} | {
        "engram_token_map", "engram_multipliers", "engram_primes", "engram_offsets",
        "target_embedding_weight", "draft_embedding_weight", "engram_wkv", "engram_wkv_scale", "engram_weight",
        "c2a_compressor_wkv", "c2a_compressor_wgate", "c1a_compressor_wkv", "compressor_norm_weight",
        "index_wk", "index_norm_weight", "index_weights_proj", "wqkv_indexed",
        "draft_wkv", "draft_wkv_scale",
        "qkv_rope_tables", "draft_rope_table",
        "draft_main_proj_weight", "draft_main_proj_scale", "draft_main_norm_weight",
        "final_norm_weight", "lm_head_weight", "markov_final_norm_weight", "markov_lm_head_weight",
        "markov_markov_w1", "markov_markov_w2", "markov_confidence_weight",
    }
    if decode_steps > 1:
        # Each decode step consumes the cache and slot state written by its predecessor.
        resident_tensors.update({
            "window_cache_pool", "compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool",
            "state_cache_pool", "draft_window_cache", "state_tokens", "state_meta",
            "mtp_token_ids_pool", "mtp_confidence_pool", "mtp_logprobs_index_pool", "mtp_logprobs_pool",
        })
    for name in resident_tensors:
        specs[name].resident = "stacked"
    configure_decode_workspace(specs.values(), decode_steps=decode_steps, host_step_tensors=host_step_tensors)

    for name in ("slot_ids", "generations", "state_meta", "state_tokens"):
        specs[name].init_value = specs[name].create_tensor()
    specs["mtp_token_ids_pool"].init_value = torch.full((EP_SIZE, POOL_ROWS), VOCAB - 1, dtype=torch.int32)
    specs["mtp_confidence_pool"].init_value = torch.ones((EP_SIZE, POOL_ROWS), dtype=torch.float32)
    specs["mtp_logprobs_index_pool"].init_value = torch.arange(COMPACT_K, dtype=torch.int32).view(1, 1, -1).expand(EP_SIZE, POOL_ROWS, -1).clone()
    specs["mtp_logprobs_index_pool"].init_value[:, :, 0] = VOCAB - 1
    specs["mtp_logprobs_pool"].init_value = torch.full((EP_SIZE, POOL_ROWS, COMPACT_K), float("-inf"), dtype=torch.float32)
    specs["mtp_logprobs_pool"].init_value[:, :, 0] = 0.0
    specs["slot_ids"].init_value[:, :active_requests] = torch.arange(active_requests, dtype=torch.int32)
    specs["generations"].init_value[:, :active_requests] = 1
    meta = specs["state_meta"].init_value[:, :active_requests]
    meta[..., state_ops.STATE_VALID] = 1
    meta[..., state_ops.STATE_GENERATION] = 1
    meta[..., state_ops.STATE_ANCHOR] = start_pos
    meta[..., state_ops.STATE_COMMITTED] = start_pos
    meta[..., state_ops.STATE_LIMIT] = limit
    meta[..., state_ops.STATE_DRAFT_COUNT] = 0
    meta[..., STATE_ENGRAM_HISTORY_START : STATE_ENGRAM_HISTORY_START + ENGRAM_HISTORY] = -1

    arguments = dict(specs)
    for name, value in scalars.items():
        arguments[name] = ScalarSpec(name, torch.int32, value, compile_runtime=True)
    return [arguments[name] for name in entry.param_names if name in arguments]


def _validate_published_metadata(tensors, active_requests):
    """Compare published decode metadata with the loaded request counts and page tables."""
    import torch

    query_starts = torch.arange(DECODE_BATCH + 1, dtype=torch.int32) * ROWS
    for rank, count in enumerate(active_requests):
        captured = int(tensors["moe_num_tokens"][rank])
        padding = tensors["target_hidden_padded"][rank, captured:]
        torch.testing.assert_close(padding, torch.zeros_like(padding), rtol=0, atol=0)
        if count == 0 or not (tensors["active_widths"][rank, :count] == ROWS).all():
            continue
        live_rows = count * ROWS
        torch.testing.assert_close(tensors["query_starts"][rank], query_starts, rtol=0, atol=0)

        slot_ids = tensors["slot_ids"][rank, :count].long()
        counts = tensors["accepted_counts"][rank, :count].long()
        anchors = tensors["state_meta"][rank, slot_ids, state_ops.STATE_ANCHOR].long() - counts
        positions = (anchors[:, None] + torch.arange(ROWS)).reshape(live_rows)
        requests = torch.arange(count).repeat_interleave(ROWS)
        pages = positions // BLOCK_SIZE
        window_table = tensors["target_window_table"][rank]
        window_blocks = window_table[requests, pages % window_table.shape[-1]]
        window_slots = window_blocks.long() * BLOCK_SIZE + positions % BLOCK_SIZE
        c1a_blocks = tensors["target_c1a_table"][rank, requests, pages]
        c1a_slots = c1a_blocks.long() * BLOCK_SIZE + positions % BLOCK_SIZE
        compressed = positions // 2
        c2a_blocks = tensors["target_c2a_table"][rank, requests, compressed // C2A_STORAGE_ROWS]
        c2a_slots = c2a_blocks.long() * C2A_STORAGE_ROWS + compressed % C2A_STORAGE_ROWS
        c2a_slots = torch.where(positions % 2 == 1, c2a_slots, -1)
        for name, values in (
            ("position_ids", positions), ("request_ids", requests),
            ("window_slots", window_slots), ("c1a_slots", c1a_slots), ("c2a_slots", c2a_slots),
        ):
            actual = tensors[name][rank]
            expected = torch.full_like(actual, -1)
            expected[:live_rows] = values
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f"Published {name} differs from request metadata")

        visible = (positions + 1).clamp(max=WINDOW)
        columns = torch.arange(WINDOW)
        history = (positions - visible + 1)[:, None] + columns
        history_pages = history // BLOCK_SIZE % window_table.shape[-1]
        history_blocks = window_table[requests[:, None], history_pages]
        indices = history_blocks.long() * BLOCK_SIZE + history % BLOCK_SIZE
        indices = torch.where(columns < visible[:, None], indices, -1)
        expected_indices = torch.full_like(tensors["window_indices"][rank], -1)
        expected_indices[:live_rows] = indices
        torch.testing.assert_close(tensors["window_indices"][rank], expected_indices, rtol=0, atol=0)



def _validate_compact_metadata(tensors, active_requests):
    """Validate the compact pool and the existing state commit on stochastic decode."""
    import torch

    for rank, request_count in enumerate(active_requests):
        for request in range(DECODE_BATCH):
            width = int(tensors["active_widths"][rank, request])
            count = int(tensors["accepted_counts"][rank, request])
            accepted = tensors["accepted_ids"][rank, request]
            if request >= request_count or width == 0:
                if width != 0 or count != 0 or torch.any(accepted != -1):
                    raise AssertionError("Inactive compact request must not commit tokens")
                continue
            if not 1 <= count <= width <= ROWS:
                raise AssertionError("Invalid compact acceptance width")
            slot = int(tensors["slot_ids"][rank, request])
            first = request * ROWS
            draft = tensors["draft_ids"][rank, request]
            decisions = tensors["target_sampled_ids"][rank, first:first + ROWS]
            if not torch.equal(accepted[:count - 1], draft[:count - 1]):
                raise AssertionError("Compact accepted prefix differs from the proposals")
            if accepted[count - 1] != decisions[count - 1, 0] or torch.any(accepted[count:] != -1):
                raise AssertionError("Compact final token or padding differs from target decisions")
            meta = tensors["state_meta"][rank, slot]
            history_size = min(count - 1, state_ops.STATE_ENGRAM_HISTORY_WIDTH)
            history = meta[STATE_ENGRAM_HISTORY_START:STATE_ENGRAM_HISTORY_START + history_size]
            if not torch.equal(history, accepted[:history_size].flip(0)):
                raise AssertionError("Engram history differs from the accepted proposal prefix")
            expected_position = tensors["position_ids"][rank, first] + count
            if meta[state_ops.STATE_ANCHOR] != expected_position or meta[state_ops.STATE_COMMITTED] != expected_position:
                raise AssertionError("Compact committed position differs from accepted prefix")
            if tensors["state_tokens"][rank, slot, 0] != accepted[count - 1]:
                raise AssertionError("Compact state anchor token differs from accepted final token")
            pool_row = (slot + 1) * MARKOV_DSPARK_QUERY_WIDTH
            pool_slice = slice(pool_row, pool_row + MARKOV_DSPARK_QUERY_WIDTH)
            if not torch.equal(tensors["mtp_token_ids_pool"][rank, pool_slice], draft):
                raise AssertionError("Compact slot token payload differs from proposal output")
            if not torch.equal(tensors["mtp_confidence_pool"][rank, pool_slice], tensors["confidences"][rank, request]):
                raise AssertionError("Compact slot confidence differs from proposal output")
            indices = tensors["mtp_logprobs_index_pool"][rank, pool_slice]
            if torch.any((indices < 0) | (indices >= VOCAB)):
                raise AssertionError("Compact proposal indices must be vocabulary IDs")
        if torch.any(tensors["mtp_token_ids_pool"][rank, :MARKOV_DSPARK_QUERY_WIDTH] != VOCAB - 1):
            raise AssertionError("Reserved compact padding slot was modified")
    print("[DSPARK] Validated compact MTP pool and stochastic state commit.", flush=True)

if __name__ == "__main__":
    import argparse
    import torch

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--lm-head-tp", type=int, default=LM_HEAD_TP_SIZE, choices=SUPPORTED_LM_HEAD_TP_SIZES)
    parser.add_argument("--decode-batch", type=int, default=DECODE_BATCH)
    parser.add_argument("--active-requests", type=int, default=1, help="number of active requests per rank in the fixture")
    parser.add_argument("--start-pos", type=int, default=2, help="committed prefix length in the fixture")
    parser.add_argument("--ep", type=int, default=EP_SIZE)
    parser.add_argument("--dp", type=int, default=EP_SIZE)
    parser.add_argument("--weight-bank-size", type=int, choices=[1, FLASH.num_hidden_layers], default=TARGET_FWD_WEIGHT_BANK_SIZE)
    parser.add_argument("--draft-weight-bank-size", type=int, choices=[1, DSPARK_DRAFT_LAYERS], default=DRAFT_WEIGHT_BANK_SIZE)
    parser.add_argument("--experts-per-rank", type=int, default=target_fwd.N_LOCAL_EXPERTS)
    parser.add_argument("--draft-experts-per-rank", type=int, default=DRAFT_N_LOCAL_EXPERTS)
    parser.add_argument("-d", "--device", default=",".join(map(str, range(EP_SIZE))))
    parser.add_argument("--balanced-routing", action="store_true")
    parser.add_argument("--packed-routed-weights", action=argparse.BooleanOptionalAction, default=False, help="pack resident routed FP4 weights for target and draft")
    add_engram_arguments(parser)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--golden-data", type=str, default=None, help="Replay a prepared input-only fixture")
    parser.add_argument("--enable-chip-swimlane", type=int, default=0, choices=range(5))
    parser.add_argument("--dispatch-slots", type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    validate_engram_group(parser, EP_SIZE)
    if not 1 <= args.active_requests <= DECODE_BATCH:
        parser.error(f"--active-requests must be between 1 and {DECODE_BATCH}")
    if (args.ep, args.dp) != (EP_SIZE, EP_SIZE):
        parser.error("--ep/--dp must match the import-time DP=EP configuration")
    devices = tuple(int(value) for value in args.device.split(","))
    if args.execution_mode:
        parser.error("DSpark decode requires A5 hardware")
    if len(devices) != EP_SIZE or len(set(devices)) != EP_SIZE or min(devices) < 0:
        parser.error(f"need {EP_SIZE} distinct non-negative device IDs")
    from golden import run
    from golden.runner import _bench_enabled, _resident_loop_sizes
    from pypto.ir import DistributedConfig
    from engram import zero_engram_window_sources

    # Size the first ring for all verification rows and retain a power-of-two heap.
    padded_batch = 1 << (DECODE_BATCH - 1).bit_length()
    ring0_bytes = max(2, padded_batch // 8) * 1024**3
    config = dict(
        backend_type="a5", execution_mode=False,
        enable_chip_swimlane=args.enable_chip_swimlane,
        distributed_config=DistributedConfig(device_ids=list(devices), num_sub_workers=0),
        ring_heap=(ring0_bytes, 2 * 1024**3, 1024**3, 512 * 1024**2), ring_dep_pool=131072,
    )
    decode_steps = sum(_resident_loop_sizes()) if _bench_enabled() else 1
    specs = build_tensor_specs(args.active_requests, start_pos=args.start_pos, decode_steps=decode_steps)
    with (
        engram_projection_codegen(),
        zero_engram_window_sources(len(devices), TARGET_FWD_ENGRAM_SHARD_ROWS, compile_only=args.compile_only) as sources,
    ):
        result = run(
            a5_default_runtime="host_build_graph",
            fn=l3_decode_fwd_dspark if args.runtime_dir else l3_decode_fwd_dspark.specialize(),
            specs=specs,
            golden_fn=None,
            config=config,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            golden_data=args.golden_data,
            window_sources=sources,
            window_memory_source=ENGRAM_STORAGE,
            persistent=True,
            reset_persistent_windows=False,
            dispatch_slots=args.dispatch_slots,
            return_tensors=True,
        )
    if result.passed and not args.compile_only:
        submitted_rows = result.tensors["attention_num_tokens"].clamp(min=0, max=TARGET_ROWS)
        active_requests = ((submitted_rows + ROWS - 1) // ROWS).tolist()
        _validate_compact_metadata(result.tensors, active_requests)
        # This reference belongs to the synthetic fixture's weights.
        if args.golden_data is None:
            if any(n != args.active_requests for n in active_requests):
                raise AssertionError("Submitted count differs from the requested batch")
            if not (result.tensors["active_widths"][:, :args.active_requests] == ROWS).all():
                raise AssertionError("Every active fixture request must verify all DSpark rows")
            expected_draft = _draft_hc_head_reference()
            for rank, count in enumerate(active_requests):
                # Zero attention, MoE and Engram outputs leave four identical
                # BF16 residual streams. Their mean at each tap is the embedding.
                live = result.tensors["target_hidden_padded"][rank, :count * ROWS].reshape(-1, 2)
                expected_pair = live.new_tensor([rank + 1, -(rank + 1)])
                torch.testing.assert_close(live, expected_pair.expand_as(live), rtol=0, atol=0)
                draft_hidden = result.tensors["draft_head_hidden"][rank, :count]
                torch.testing.assert_close(draft_hidden, expected_draft.expand_as(draft_hidden), rtol=0, atol=2 ** -8)
        _validate_published_metadata(result.tensors, active_requests)
    if not result.passed:
        raise SystemExit(result.error or 1)
