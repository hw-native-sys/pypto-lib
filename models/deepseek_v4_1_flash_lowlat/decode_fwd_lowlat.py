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
"""V4.1 DSpark recurrent decode stages for one tensor-parallel request."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"


import pypto.language as pl
import pypto.language.distributed as pld
import torch

from . import decode_metadata as state_ops
from . import mla_reuse_weights
from .comm_mesh import MESH_SIGNAL_ROWS, MESH_WINDOW_ROWS
from .compressor import STATE_WIDTH
from .config import (
    B_DYN,
    BLOCK_SIZE,
    COMPACT_GREEDY_PROPOSALS,
    COMPRESSED_CACHE_BYTES,
    COMPRESSED_POOL_UNIT_ROWS,
    DECODE_BATCH,
    DECODE_SEQ,
    DRAFT_EXPERTS,
    DRAFT_WEIGHT_BANK_SIZE,
    DSPARK_DRAFT_LAYERS,
    DSPARK_QUERY_WIDTH,
    REPLAY_DRAFTS,
    REPLAY_TOKENS,
    FLASH,
    HAS_OUTER_CALENDAR_HASH,
    GREEDY_DECODE,
    INDEX_CACHE_GROUP,
    LM_HEAD_TP_SIZE,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    MIN_DRAFT_TABLE_PAGES,
    MIN_WINDOW_TABLE_PAGES,
    MOE_INTER_LOCAL,
    MOE_TOKENS,
    MX_GROUP,
    N_EXPERTS,
    ORI_BLOCKS_DYN,
    STATE_CAPACITY,
    T_DYN,
    T_PAD,
    TABLE_DYN,
    TP_SIZE,
    VOCAB_PER_TP,
    ROUTED_W13_PANELS,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W2_PANELS,
    ROUTED_W2_PANEL_BYTES,
    W2_K,
    WEIGHT_BANK_SIZE,
    WINDOW_CACHE_BYTES,
)
from .decode_metadata import (
    REJECTION_STATE_META_WIDTH,
    ROPE_HALF,
    STATE_ENGRAM_HISTORY_START,
    STATE_TOKEN_WIDTH,
    WINDOW_TABLE_DYN,
    commit_drafts,
    decode_accept,
    decode_prepare,
    prepare_rejection_proposals,
    store_greedy_proposal_probs,
    store_proposal_probs,
)
from .decode_metadata import ROPE_ROWS_DYN as DRAFT_ROPE_ROWS_DYN
from .dspark_drafter import (
    DRAFT_BOUND_BYTES, DSPARK_CTX_WS_BYTES, FUSE_DSPARK_TP8, GROUP_DRAFT, MAIN_IN,
    bind_draft_weights, dspark_context_precompute, dspark_drafter,
)
from .engram import (
    ENGRAM_K,
    ENGRAM_ROWS,
    ENGRAM_SHARD_ROWS,
    ENGRAM_STORAGE,
    ENGRAM_WINDOW_ROWS,
    KV_OUT_LOCAL,
    N_HASH_COLS,
    NGRAM_SIZE,
)
from .hc import hc_head_norm, hc_head_norm_store
from .lm_head import (
    MEGA_LM_HEAD_TP8,
    VOCAB,
    clear_decode_signals,
    clear_decode_signals_guarded,
    lm_head,
    lm_head_markov_fused_tp8,
    lm_head_draft_fused_tp8,
    lm_head_greedy,
    lm_head_project,
    lm_head_project_direct,
    lm_head_target_greedy_tp8,
    lm_head_target_tap_tp8,
    publish_first_logit,
)
from .markov import (
    LOGIT_ROWS,
    MARKOV_RANK,
    MARKOV_SHARD_PAD,
    markov_filtered_fallback_tp8,
    markov_propose,
    markov_propose_fast_tp8,
    markov_propose_greedy,
    markov_propose_resident,
)
from .markov import VOCAB_TILE as MARKOV_VOCAB_TILE
from .quant import unpack_quantized_cache
from .rope_tables import ROPE_ROWS_DYN, prepare_forward_rope_tables
from .sample import (
    ACCEPT_STREAM,
    PROPOSAL_STREAM,
    SAMPLED_IDS_PAD,
    dspark_rejection_sample,
    dspark_verify_greedy,
    golden_uniform,
    lm_verify_tp8,
)
from .tp_embedding import tp_embedding
from .vocab_argmax import WINNER_WORDS
from models.deepseek_v4_1_flash_lowlat.target_layers import (
    C2A_SOURCE_COUNT,
    COMPRESSED_SOURCE_UNITS,
    COMPRESSOR_NORM_ROWS,
    DSPARK_MAIN_IN,
    FUSE_FINAL_TARGET_MESH_TP8,
    FUSE_LM_VERIFY_TP8,
    FUSE_TARGET_ENTRY,
    PACKED_REUSE,
    FWD_C1A_TABLE_DYN,
    FWD_C2A_TABLE_DYN,
    FWD_CMP_BLOCKS_DYN,
    FWD_INDEX_BLOCKS_DYN,
    FWD_ORI_BLOCKS_DYN,
    FWD_STATE_BLOCKS_DYN,
    HC_DIM,
    HEAD_DIM,
    INDEX_DIM,
    INDEX_H,
    INDEX_SOURCE_COUNT,
    KV_SOURCE_COUNT as KV_SOURCE_COUNT,
    MIX_HC,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    ROPE_DIM,
    decode_fwd,
)

ROWS = DECODE_SEQ
TARGET_ROWS = DECODE_BATCH * ROWS
PADDED_ROWS = (TARGET_ROWS + 15) // 16 * 16
D = FLASH.hidden_size
HC_MULT = FLASH.hc_mult
WINDOW = FLASH.sliding_window
FUSE_MARKOV_TP8 = DECODE_BATCH == 1 and TP_SIZE == 8 and DSPARK_QUERY_WIDTH in (5, 7) and VOCAB == 129280
FUSE_FINAL_DRAFT_MESH_TP8 = (
    FUSE_DSPARK_TP8 and FUSE_MARKOV_TP8 and MEGA_LM_HEAD_TP8 and DSPARK_QUERY_WIDTH == 7
)
GREEDY_MARKOV_MODE = 7 if COMPACT_GREEDY_PROPOSALS else 5
PRECOMPUTE_DSPARK_CONTEXT = FUSE_DSPARK_TP8 and GROUP_DRAFT
TARGET_WITH_TAP = (
    FUSE_FINAL_TARGET_MESH_TP8 and PRECOMPUTE_DSPARK_CONTEXT and FUSE_FINAL_DRAFT_MESH_TP8
    and COMPACT_GREEDY_PROPOSALS
)
FINAL_WIRE_MODE = int(TARGET_WITH_TAP)
DRAFT_BIND_BYTES = DRAFT_BOUND_BYTES if TARGET_WITH_TAP else 1


@pl.jit(auto_scope=False)
def decode_fwd_rank(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    target_embedding_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    target_window_table: pl.Tensor[[DECODE_BATCH, WINDOW_TABLE_DYN], pl.INT32],
    target_c2a_table: pl.Tensor[[DECODE_BATCH, FWD_C2A_TABLE_DYN], pl.INT32],
    target_c1a_table: pl.Tensor[[DECODE_BATCH, FWD_C1A_TABLE_DYN], pl.INT32],
    engram_token_map: pl.Tensor[[VOCAB], pl.INT32],
    engram_multipliers: pl.Tensor[[2, NGRAM_SIZE], pl.INT64],
    engram_primes: pl.Tensor[[2, N_HASH_COLS], pl.INT32],
    engram_offsets: pl.Tensor[[2, N_HASH_COLS], pl.INT32],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[COMPRESSOR_NORM_ROWS * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    sampling_temperatures: pl.Tensor[[TARGET_ROWS], pl.FP32],
    sampling_top_ks: pl.Tensor[[TARGET_ROWS], pl.INT32],
    sampling_top_ps: pl.Tensor[[TARGET_ROWS], pl.FP32],
    sampling_seeds: pl.Tensor[[TARGET_ROWS], pl.INT32],
    draft_table: pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH, TABLE_DYN], pl.INT32],
    draft_cos: pl.Tensor[[DRAFT_ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    draft_sin: pl.Tensor[[DRAFT_ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    draft_main_proj_weight: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN],
    draft_main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    draft_main_norm_weight: pl.Tensor[[D], pl.BF16],
    zero_prefill_tokens: pl.Tensor[[B_DYN], pl.INT64],
    draft_embedding_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    draft_hc_attn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    draft_hc_attn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    draft_hc_attn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    draft_attn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    draft_wq_a: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    draft_wq_a_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, Q_LORA], pl.FP8E8M0],
    draft_q_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA], pl.BF16],
    draft_wq_b: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    draft_wq_b_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    draft_wkv: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    draft_wkv_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    draft_kv_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, HEAD_DIM], pl.BF16],
    draft_attn_sink: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_H], pl.FP32],
    draft_wo_a: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    draft_wo_a_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // MX_GROUP, O_LORA], pl.FP8E8M0],
    draft_wo_b: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    draft_wo_b_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0],
    draft_hc_ffn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    draft_hc_ffn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    draft_hc_ffn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    draft_ffn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    draft_gate_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS, D], pl.BF16],
    draft_correction_bias: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS], pl.FP32],
    draft_routed_w13: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    draft_routed_w13_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    draft_routed_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    draft_routed_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    draft_shared_w1: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    draft_shared_w1_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER_LOCAL], pl.FP8E8M0],
    draft_shared_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    draft_shared_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, W2_K // MX_GROUP, D], pl.FP8E8M0],
    draft_shared_w3: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    draft_shared_w3_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER_LOCAL], pl.FP8E8M0],
    markov_final_norm_weight: pl.Tensor[[D], pl.BF16],
    markov_lm_head_weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    markov_markov_w1: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    markov_markov_w2: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    markov_confidence_weight: pl.Tensor[[1, D + MARKOV_RANK], pl.FP32],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    markov_logits_window: pld.DistributedTensor[[LOGIT_ROWS, VOCAB], pl.BF16],
    markov_logits_done: pld.DistributedTensor[[DSPARK_QUERY_WIDTH * LM_HEAD_TP_SIZE, 1], pl.INT32],
    sampling_logits_window: pld.DistributedTensor[[PADDED_ROWS, VOCAB], pl.BF16],
    sampling_logits_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    target_winners_window: pld.DistributedTensor[[TARGET_ROWS * TP_SIZE, WINNER_WORDS], pl.INT32],
    markov_winners_window: pld.DistributedTensor[[DSPARK_QUERY_WIDTH * TP_SIZE, WINNER_WORDS], pl.INT32],
    engram_kv_window: pl.InOut[pld.DistributedTensor[[ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], pl.BF16]],
    engram_signal: pl.InOut[pld.DistributedTensor[[TP_SIZE, 1], pl.INT32]],
    state_tokens: pl.InOut[pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    draft_window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    active_widths: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    x_hc: pl.Out[pl.Tensor[[PADDED_ROWS, HC_MULT, D], pl.FP32]],
    pre_mix: pl.Out[pl.Tensor[[PADDED_ROWS, HC_MULT], pl.FP32]],
    position_ids: pl.Out[pl.Tensor[[PADDED_ROWS], pl.INT32]],
    request_ids: pl.Out[pl.Tensor[[PADDED_ROWS], pl.INT32]],
    window_slots: pl.Out[pl.Tensor[[PADDED_ROWS], pl.INT64]],
    window_indices: pl.Out[pl.Tensor[[PADDED_ROWS, WINDOW], pl.INT32]],
    c2a_slots: pl.Out[pl.Tensor[[PADDED_ROWS], pl.INT64]],
    c1a_slots: pl.Out[pl.Tensor[[PADDED_ROWS], pl.INT64]],
    query_starts: pl.Out[pl.Tensor[[DECODE_BATCH + 1], pl.INT32]],
    target_hidden_padded: pl.Out[pl.Tensor[[PADDED_ROWS, DSPARK_MAIN_IN], pl.BF16]],
    target_sampled_ids: pl.Out[pl.Tensor[[TARGET_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    accepted_ids: pl.Out[pl.Tensor[[DECODE_BATCH, DECODE_SEQ], pl.INT32]],
    accepted_counts: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    num_sampled: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    last_sampled: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT64]],
    anchor_ids: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT64]],
    first_query_positions: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    context_slots: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH * DECODE_SEQ], pl.INT64]],
    context_rope_cos: pl.Out[pl.Tensor[[DECODE_BATCH * DECODE_SEQ, ROPE_HALF], pl.FP32]],
    context_rope_sin: pl.Out[pl.Tensor[[DECODE_BATCH * DECODE_SEQ, ROPE_HALF], pl.FP32]],
    query_rope_cos: pl.Out[pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, ROPE_HALF], pl.FP32]],
    query_rope_sin: pl.Out[pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, ROPE_HALF], pl.FP32]],
    draft_head_hidden: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16]],
    draft_ids: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.INT32]],
    confidences: pl.Out[pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.FP32]],
    committed: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
    latency_replay: pl.constexpr = False,
):
    """Verify one rank's draft block and publish its next proposals."""
    local_x_hc = x_hc
    local_pre_mix = pre_mix
    local_position_ids = position_ids
    local_request_ids = request_ids
    local_window_slots = window_slots
    local_window_indices = window_indices
    local_c2a_slots = c2a_slots
    local_c1a_slots = c1a_slots
    local_query_starts = query_starts
    local_target_hidden_padded = target_hidden_padded
    target_window_table.bind_dynamic(1, WINDOW_TABLE_DYN)
    target_c2a_table.bind_dynamic(1, FWD_C2A_TABLE_DYN)
    target_c1a_table.bind_dynamic(1, FWD_C1A_TABLE_DYN)
    freqs_cos.bind_dynamic(1, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(1, ROPE_ROWS_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    c2a_index_block_table.bind_dynamic(0, B_DYN)
    c2a_index_block_table.bind_dynamic(1, FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(0, B_DYN)
    c1a_index_block_table.bind_dynamic(1, FWD_C1A_TABLE_DYN)
    state_block_table.bind_dynamic(0, B_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    draft_table.bind_dynamic(2, TABLE_DYN)
    draft_cos.bind_dynamic(0, DRAFT_ROPE_ROWS_DYN)
    draft_sin.bind_dynamic(0, DRAFT_ROPE_ROWS_DYN)
    zero_prefill_tokens.bind_dynamic(0, B_DYN)
    draft_window_cache.bind_dynamic(1, ORI_BLOCKS_DYN)
    draft_head_hidden.bind_dynamic(0, B_DYN)
    draft_ids.bind_dynamic(0, B_DYN)
    confidences.bind_dynamic(0, B_DYN)
    if HAS_OUTER_CALENDAR_HASH:
        pl.system.set_outer_calendar_hash(0)
    draft_bound = pl.create_tensor([DRAFT_BIND_BYTES], dtype=pl.UINT8)
    if TARGET_WITH_TAP:
        with pl.spmd(7, name_hint="bind_draft_weights", allow_early_resolve=True) as draft_ready:
            bind_draft_weights(
                draft_ffn_norm_weight, draft_hc_ffn_fn, draft_hc_ffn_scale, draft_hc_ffn_base,
                draft_gate_weight, draft_correction_bias, draft_routed_w13, draft_routed_w13_scale,
                draft_routed_w2, draft_routed_w2_scale, draft_shared_w1, draft_shared_w1_scale,
                draft_shared_w2, draft_shared_w2_scale, draft_shared_w3, draft_shared_w3_scale,
                draft_wkv, draft_wkv_scale, draft_kv_norm_weight,
                draft_attn_sink, draft_wo_a, draft_wo_a_scale, draft_wo_b, draft_wo_b_scale,
                draft_bound, DRAFT_WEIGHT_BANK_SIZE,
            )
    else:
        draft_ready = pl.system.task_invalid()
    sample_row_indices = pl.create_tensor([PADDED_ROWS], dtype=pl.INT32)
    _widths, target_ids, engram_ids = decode_prepare(
        slot_ids, generations, state_tokens, state_meta,
        active_widths, target_window_table, target_c2a_table, target_c1a_table,
        local_position_ids, local_request_ids, local_window_slots,
        local_window_indices, local_c2a_slots, local_c1a_slots, local_query_starts, sample_row_indices,
        engram_token_map, engram_multipliers, engram_primes, engram_offsets,
    )
    if not FUSE_TARGET_ENTRY:
        tp_embedding(target_ids, target_embedding_weight, local_x_hc, local_pre_mix,
                     mesh_window, mesh_signal, rank, 1, TARGET_ROWS)
    # Device metadata masks unused verification rows in this fixed-capacity graph.
    _fwd_x, _fwd_pre, l39_res, l39_part, l39_mix = decode_fwd(
        engram_ids, engram_scales, engram_payload, engram_wkv, engram_wkv_scale, engram_weight,
        engram_kv_window, engram_signal,
        local_x_hc, local_pre_mix, local_target_hidden_padded, hc_attn_fn,
        hc_attn_scale, hc_attn_base, attn_norm_weight, wq_a,
        q_norm_weight, wq_b, wkv, kv_norm_weight,
        attn_sink, wo_a, wo_a_scale, wo_b,
        freqs_cos, freqs_sin, local_window_slots, local_window_indices,
        window_cache_pool, compressed_cache_pool, local_request_ids, local_position_ids,
        index_cache_pool, index_cache_scale_pool, c2a_index_block_table, c1a_index_block_table,
        c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv, local_query_starts,
        state_block_table, state_cache_pool, compressor_norm_weight, local_c2a_slots,
        local_c1a_slots, index_wk, index_norm_weight, index_wq_b,
        index_weights_proj, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        ffn_norm_weight, gate_weight, correction_bias, routed_w13,
        routed_w2, shared_w1, shared_w2,
        shared_w3, mesh_window, mesh_signal, pl.cast(TARGET_ROWS, pl.INT32), rank,
        wq_a_scale, wq_b_scale, wkv_scale, wo_b_scale,
        index_wq_b_scale, routed_w13_scale, routed_w2_scale,
        shared_w1_scale, shared_w2_scale, shared_w3_scale,
        defer_final_mesh=FUSE_FINAL_TARGET_MESH_TP8,
        target_ids=target_ids, embedding_weight=target_embedding_weight, draft_ready=draft_ready,
    )
    context_workspace = pl.create_tensor([DSPARK_CTX_WS_BYTES], dtype=pl.UINT8)
    if TARGET_WITH_TAP:
        if latency_replay:
            replay_drafts = pl.cast(REPLAY_DRAFTS, pl.INT32)
        else:
            replay_drafts = pl.cast(0, pl.INT32)
        sample_proj_done = lm_head_target_tap_tp8(
            lm_head_weight, final_norm_weight, active_widths, slot_ids, generations,
            l39_res, l39_part, l39_mix, mesh_window, mesh_signal, local_target_hidden_padded,
            draft_main_proj_weight, draft_main_proj_scale, draft_main_norm_weight, draft_wkv, draft_wkv_scale,
            state_tokens, state_meta, local_x_hc, target_winners_window, sampling_logits_window,
            sampling_logits_done, target_sampled_ids, context_workspace, accepted_ids, accepted_counts,
            num_sampled, last_sampled, anchor_ids, first_query_positions, draft_embedding_weight,
            pl.cast(pl.tensor.dim(draft_table, 2), pl.INT32), rank,
            replay_drafts, pl.cast(DRAFT_WEIGHT_BANK_SIZE, pl.INT32),
        )
    elif GREEDY_DECODE:
        if FUSE_LM_VERIFY_TP8 and MEGA_LM_HEAD_TP8:
            sample_proj_done = lm_head_target_greedy_tp8(
                local_x_hc, local_pre_mix, final_norm_weight, lm_head_weight,
                active_widths, slot_ids, generations, state_tokens, state_meta,
                target_winners_window, sampling_logits_window, sampling_logits_done,
                target_sampled_ids, rank,
                fuse_mesh=FUSE_FINAL_TARGET_MESH_TP8,
                mesh_residual=l39_res, mesh_partial=l39_part, mesh_hc_mix=l39_mix,
                mesh_window=mesh_window, mesh_signal=mesh_signal, mesh_epoch=81,
            )
        else:
            sample_proj_done = pl.system.task_invalid()
            sample_hidden = local_x_hc[:TARGET_ROWS, :, :]
            sample_pre_mix = local_pre_mix[:TARGET_ROWS, :]
            sample_normalized = pl.create_tensor([TARGET_ROWS, D], dtype=pl.BF16)
            hc_head_norm(
                sample_hidden, sample_pre_mix, final_norm_weight,
                sample_normalized, TARGET_ROWS, worker_limit=64, active_only=True,
            )
            proposals = pl.create_tensor([TARGET_ROWS, SAMPLED_IDS_PAD], dtype=pl.INT32)
            prepare_rejection_proposals(slot_ids, generations, active_widths, state_tokens, state_meta, proposals)
            shard = pl.create_tensor([PADDED_ROWS, VOCAB_PER_TP], dtype=pl.BF16)
            lm_head_project(sample_normalized, lm_head_weight, sample_row_indices, shard, pl.cast(0, pl.INDEX))
            publish_first_logit(shard, sampling_logits_window, rank)
            winners = pl.create_tensor([TARGET_ROWS, WINNER_WORDS], dtype=pl.INT32)
            lm_head_greedy(shard, target_winners_window, sampling_logits_done, rank, TARGET_ROWS, winners)
            dspark_verify_greedy(winners, active_widths, proposals, target_sampled_ids, TARGET_ROWS)
    elif FUSE_LM_VERIFY_TP8:
        sample_normalized = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        hc_head_norm(
            local_x_hc, local_pre_mix, final_norm_weight,
            sample_normalized, TARGET_ROWS, worker_limit=64, active_only=False,
        )
        sample_shard, sample_proj_done = lm_head_project_direct(sample_normalized, lm_head_weight)
        proposals = pl.create_tensor([TARGET_ROWS, SAMPLED_IDS_PAD], dtype=pl.INT32)
        prepare_rejection_proposals(slot_ids, generations, active_widths, state_tokens, state_meta, proposals)
        lm_verify_tp8(
            sample_shard, active_widths, proposals, state_meta,
            sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, local_position_ids,
            sampling_logits_window, sampling_logits_done, target_sampled_ids, rank, TARGET_ROWS,
        )
    else:
        sample_proj_done = pl.system.task_invalid()
        sample_hidden = local_x_hc[:TARGET_ROWS, :, :]
        sample_pre_mix = local_pre_mix[:TARGET_ROWS, :]
        sample_normalized = pl.create_tensor([TARGET_ROWS, D], dtype=pl.BF16)
        hc_head_norm(
            sample_hidden, sample_pre_mix, final_norm_weight,
            sample_normalized, TARGET_ROWS, worker_limit=64, active_only=True,
        )
        sample_logits = pl.create_tensor([PADDED_ROWS, VOCAB], dtype=pl.FP32)
        lm_head(
            sample_normalized, lm_head_weight, sample_row_indices, sample_logits,
            sampling_logits_window, sampling_logits_done, rank, TARGET_ROWS,
        )
        proposals = pl.create_tensor([TARGET_ROWS, SAMPLED_IDS_PAD], dtype=pl.INT32)
        prepare_rejection_proposals(slot_ids, generations, active_widths, state_tokens, state_meta, proposals)
        dspark_rejection_sample(
            sample_logits[:TARGET_ROWS, :], active_widths, proposals, state_meta,
            sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, local_position_ids,
            target_sampled_ids,
        )
    context_ready = pl.system.task_invalid()
    if TARGET_WITH_TAP:
        context_ready = sample_proj_done
    elif PRECOMPUTE_DSPARK_CONTEXT:
        context_ready = dspark_context_precompute(
            local_target_hidden_padded,
            context_workspace,
            draft_main_proj_weight, draft_main_proj_scale,
            draft_wkv, draft_wkv_scale,
            draft_main_norm_weight, draft_kv_norm_weight,
            pl.cast(TARGET_ROWS, pl.INT32), sample_proj_done,
        )
    markov_row_indices = pl.create_tensor([LOGIT_ROWS], dtype=pl.INT32)
    if TARGET_WITH_TAP:
        target_hidden = local_target_hidden_padded[:TARGET_ROWS, :]
    else:
        target_hidden = decode_accept(
            slot_ids, generations, active_widths, target_sampled_ids,
            state_tokens, state_meta, accepted_ids, accepted_counts,
            num_sampled, last_sampled, anchor_ids, first_query_positions,
            local_target_hidden_padded, draft_table, draft_cos, draft_sin,
            context_slots, context_rope_cos, context_rope_sin, query_rope_cos, query_rope_sin,
            markov_row_indices, latency_replay,
        )
    draft_x_hc = pl.create_tensor([MOE_TOKENS, HC_MULT, D], dtype=pl.FP32)
    draft_pre_mix = pl.create_tensor([MOE_TOKENS, HC_MULT], dtype=pl.FP32)
    d2_res, d2_part, d2_mix = dspark_drafter(
        target_hidden, draft_main_proj_weight, draft_main_proj_scale, draft_main_norm_weight, num_sampled,
        last_sampled, zero_prefill_tokens, anchor_ids, first_query_positions,
        draft_table, context_slots, context_rope_cos, context_rope_sin,
        query_rope_cos, query_rope_sin, draft_embedding_weight, draft_hc_attn_fn,
        draft_hc_attn_scale, draft_hc_attn_base, draft_attn_norm_weight, draft_wq_a,
        draft_wq_a_scale, draft_q_norm_weight, draft_wq_b, draft_wq_b_scale,
        draft_wkv, draft_wkv_scale, draft_kv_norm_weight, draft_attn_sink,
        draft_wo_a, draft_wo_a_scale, draft_wo_b, draft_wo_b_scale,
        draft_window_cache, draft_hc_ffn_fn, draft_hc_ffn_scale, draft_hc_ffn_base,
        draft_ffn_norm_weight, draft_gate_weight, draft_correction_bias, draft_routed_w13,
        draft_routed_w13_scale, draft_routed_w2, draft_routed_w2_scale,
        draft_shared_w1, draft_shared_w1_scale, draft_shared_w2,
        draft_shared_w2_scale, draft_shared_w3, draft_shared_w3_scale, draft_x_hc, draft_pre_mix,
        mesh_window, mesh_signal, rank, sample_proj_done,
        defer_final_mesh=FUSE_FINAL_DRAFT_MESH_TP8,
        context_workspace=context_workspace,
        context_ready=context_ready,
        precomputed_context=PRECOMPUTE_DSPARK_CONTEXT,
        tap_accept=TARGET_WITH_TAP, bound_workspace=draft_bound, tap_cos=draft_cos, tap_sin=draft_sin,
    )
    markov_batch = pl.tensor.dim(num_sampled, 0)
    markov_rows = markov_batch * DSPARK_QUERY_WIDTH
    markov_flat_hidden = pl.reshape(draft_head_hidden, [markov_rows, D])
    if GREEDY_DECODE:
        if FUSE_FINAL_DRAFT_MESH_TP8 and COMPACT_GREEDY_PROPOSALS:
            lm_head_markov_fused_tp8(
                draft_x_hc, draft_pre_mix, markov_final_norm_weight, markov_lm_head_weight,
                anchor_ids, markov_markov_w1, markov_markov_w2,
                markov_confidence_weight, sampling_temperatures, sampling_top_ks, sampling_top_ps,
                slot_ids, generations, d2_res, d2_part, d2_mix, draft_head_hidden,
                markov_logits_window, markov_logits_done, state_tokens, state_meta,
                mesh_signal, engram_signal, sampling_logits_done, mesh_window, rank,
                draft_ids, confidences, committed, direct_final=FINAL_WIRE_MODE,
            )
        elif FUSE_MARKOV_TP8 and MEGA_LM_HEAD_TP8:
            markov_shard, _ = lm_head_draft_fused_tp8(
                draft_x_hc, draft_pre_mix, markov_final_norm_weight,
                markov_lm_head_weight, markov_flat_hidden,
                fuse_mesh=FUSE_FINAL_DRAFT_MESH_TP8,
                mesh_residual=d2_res, mesh_partial=d2_part, mesh_hc_mix=d2_mix,
                mesh_window=mesh_window, mesh_signal=mesh_signal, rank=rank, mesh_epoch=88,
            )
            markov_propose_fast_tp8(
                markov_shard, draft_head_hidden, anchor_ids, markov_markov_w1, markov_markov_w2,
                markov_confidence_weight, sampling_temperatures, sampling_top_ks, sampling_top_ps,
                sampling_seeds, first_query_positions, slot_ids, generations,
                markov_logits_window, markov_logits_done, draft_ids, confidences,
                state_tokens, state_meta, committed, rank,
                mesh_signal, engram_signal, sampling_logits_done, mode=GREEDY_MARKOV_MODE,
            )
        else:
            markov_hidden = draft_x_hc[:markov_rows, :, :]
            markov_pre_mix = draft_pre_mix[:markov_rows, :]
            markov_normalized = pl.create_tensor([markov_rows, D], dtype=pl.BF16)
            hc_head_norm_store(
                markov_hidden, markov_pre_mix, markov_final_norm_weight,
                markov_normalized, markov_flat_hidden, markov_rows, worker_limit=64, row_tile=2,
            )
            draft_base = pl.create_tensor([LOGIT_ROWS, MARKOV_SHARD_PAD], dtype=pl.BF16)
            offset = pl.cast(rank * VOCAB_PER_TP % MARKOV_VOCAB_TILE, pl.INDEX)
            lm_head_project(markov_normalized, markov_lm_head_weight, markov_row_indices, draft_base, offset)
            markov_history = pl.create_tensor([DSPARK_QUERY_WIDTH, WINNER_WORDS], dtype=pl.INT32)
            if TP_SIZE == 8 and pl.system.available_cluster_count() == 32:
                markov_propose_resident(
                    draft_base, draft_head_hidden, anchor_ids, markov_markov_w1, markov_markov_w2,
                    markov_confidence_weight, draft_ids, confidences, markov_winners_window, markov_logits_done,
                    markov_history, rank, TP_SIZE, True,
                )
            else:
                markov_propose_greedy(
                    draft_base, draft_head_hidden, anchor_ids, markov_markov_w1, markov_markov_w2,
                    markov_confidence_weight, draft_ids, confidences, markov_winners_window, markov_logits_done,
                    markov_history, rank, TP_SIZE,
                )
            if not COMPACT_GREEDY_PROPOSALS:
                store_greedy_proposal_probs(slot_ids, generations, state_meta, draft_ids)
            commit_drafts(
                slot_ids, generations, draft_ids, state_tokens, state_meta, committed,
                COMPACT_GREEDY_PROPOSALS,
            )
            clear_decode_signals(committed, mesh_signal, engram_signal, sampling_logits_done, markov_logits_done)
    elif FUSE_MARKOV_TP8:
        if MEGA_LM_HEAD_TP8:
            markov_shard, _ = lm_head_draft_fused_tp8(
                draft_x_hc, draft_pre_mix, markov_final_norm_weight,
                markov_lm_head_weight, markov_flat_hidden,
                fuse_mesh=FUSE_FINAL_DRAFT_MESH_TP8,
                mesh_residual=d2_res, mesh_partial=d2_part, mesh_hc_mix=d2_mix,
                mesh_window=mesh_window, mesh_signal=mesh_signal, rank=rank, mesh_epoch=88,
            )
        else:
            markov_normalized = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
            hc_head_norm_store(
                draft_x_hc, draft_pre_mix, markov_final_norm_weight,
                markov_normalized, markov_flat_hidden, markov_rows, worker_limit=64, row_tile=1,
            )
            markov_shard, _ = lm_head_project_direct(markov_normalized, markov_lm_head_weight)
        fast_markov, markov_handled = markov_propose_fast_tp8(
            markov_shard, draft_head_hidden, anchor_ids, markov_markov_w1, markov_markov_w2,
            markov_confidence_weight, sampling_temperatures, sampling_top_ks, sampling_top_ps,
            sampling_seeds, first_query_positions, slot_ids, generations,
            markov_logits_window, markov_logits_done, draft_ids, confidences,
            state_tokens, state_meta, committed, rank,
            mesh_signal, engram_signal, sampling_logits_done, mode=4,
        )
        markov_filtered_fallback_tp8(
            markov_shard, draft_head_hidden, anchor_ids, markov_markov_w1, markov_markov_w2,
            markov_confidence_weight, sampling_temperatures, sampling_top_ks, sampling_top_ps,
            sampling_seeds, first_query_positions, slot_ids, generations,
            markov_logits_window, markov_logits_done, draft_ids, confidences,
            state_tokens, state_meta, committed, rank, markov_handled, fast_markov,
        )
        clear_decode_signals_guarded(
            committed, mesh_signal, engram_signal, sampling_logits_done, markov_logits_done,
            markov_handled, fast_markov,
        )
    else:
        markov_hidden = draft_x_hc[:markov_rows, :, :]
        markov_pre_mix = draft_pre_mix[:markov_rows, :]
        markov_normalized = pl.create_tensor([markov_rows, D], dtype=pl.BF16)
        hc_head_norm_store(
            markov_hidden, markov_pre_mix, markov_final_norm_weight,
            markov_normalized, markov_flat_hidden, markov_rows, worker_limit=64, row_tile=2,
        )
        markov_logits = pl.create_tensor([LOGIT_ROWS, VOCAB], dtype=pl.FP32)
        lm_head(
            markov_normalized, markov_lm_head_weight, markov_row_indices, markov_logits,
            markov_logits_window, markov_logits_done, rank, DSPARK_QUERY_WIDTH,
        )
        markov_base_logits = pl.reshape(markov_logits[:markov_rows, :], [markov_batch, DSPARK_QUERY_WIDTH, VOCAB])
        proposal_probs = pl.create_tensor([markov_batch, DSPARK_QUERY_WIDTH * VOCAB], dtype=pl.FP32)
        markov_propose(
            markov_base_logits, draft_head_hidden, anchor_ids, markov_markov_w1, markov_markov_w2,
            markov_confidence_weight, sampling_temperatures, sampling_top_ks, sampling_top_ps,
            sampling_seeds, first_query_positions, draft_ids, confidences, proposal_probs,
        )
        store_proposal_probs(slot_ids, generations, state_meta, proposal_probs)
        commit_drafts(slot_ids, generations, draft_ids, state_tokens, state_meta, committed, False)
        clear_decode_signals(committed, mesh_signal, engram_signal, sampling_logits_done, markov_logits_done)


@pl.jit.host
def decode_fwd_lowlat(
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    slot_ids: pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT32]],
    generations: pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT32]],
    target_embedding_weight: pl.Array[TP_SIZE, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    target_window_table: pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH, WINDOW_TABLE_DYN], pl.INT32]],
    target_c2a_table: pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH, FWD_C2A_TABLE_DYN], pl.INT32]],
    target_c1a_table: pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH, FWD_C1A_TABLE_DYN], pl.INT32]],
    engram_token_map: pl.Array[TP_SIZE, pl.Tensor[[VOCAB], pl.INT32]],
    engram_multipliers: pl.Array[TP_SIZE, pl.Tensor[[2, NGRAM_SIZE], pl.INT64]],
    engram_primes: pl.Array[TP_SIZE, pl.Tensor[[2, N_HASH_COLS], pl.INT32]],
    engram_offsets: pl.Array[TP_SIZE, pl.Tensor[[2, N_HASH_COLS], pl.INT32]],
    engram_wkv: pl.Array[TP_SIZE, pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN]],
    engram_wkv_scale: pl.Array[TP_SIZE, pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0]],
    engram_weight: pl.Array[TP_SIZE, pl.Tensor[[2, HC_MULT, D], pl.FP32]],
    hc_attn_fn: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_attn_base: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    attn_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    wq_a: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0]],
    q_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16]],
    wq_b: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0]],
    wkv: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0]],
    kv_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32]],
    wo_a: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0]],
    wo_b: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0]],
    freqs_cos: pl.Array[TP_SIZE, pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32]],
    freqs_sin: pl.Array[TP_SIZE, pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32]],
    c2a_index_block_table: pl.Array[TP_SIZE, pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32]],
    c1a_index_block_table: pl.Array[TP_SIZE, pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32]],
    c2a_compressor_wkv: pl.Array[TP_SIZE, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c2a_compressor_wgate: pl.Array[TP_SIZE, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c1a_compressor_wkv: pl.Array[TP_SIZE, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    state_block_table: pl.Array[TP_SIZE, pl.Tensor[[B_DYN, 1], pl.INT32]],
    compressor_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[COMPRESSOR_NORM_ROWS * HEAD_DIM], pl.BF16]],
    index_wk: pl.Array[TP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16]],
    index_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16]],
    index_wq_b: pl.Array[TP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN]],
    index_wq_b_scale: pl.Array[TP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0]],
    index_weights_proj: pl.Array[TP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16]],
    hc_ffn_fn: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_ffn_base: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    ffn_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    gate_weight: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32]],
    routed_w13: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8]],
    routed_w13_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D // MX_GROUP * (2 * W2_K)], pl.FP8E8M0]],
    routed_w2: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8]],
    routed_w2_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, W2_K // MX_GROUP * D], pl.FP8E8M0]],
    shared_w1: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0]],
    shared_w2: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0]],
    shared_w3: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[TP_SIZE, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0]],
    final_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[D], pl.BF16]],
    lm_head_weight: pl.Array[TP_SIZE, pl.Tensor[[D, VOCAB_PER_TP], pl.BF16]],
    sampling_temperatures: pl.Array[TP_SIZE, pl.Tensor[[TARGET_ROWS], pl.FP32]],
    sampling_top_ks: pl.Array[TP_SIZE, pl.Tensor[[TARGET_ROWS], pl.INT32]],
    sampling_top_ps: pl.Array[TP_SIZE, pl.Tensor[[TARGET_ROWS], pl.FP32]],
    sampling_seeds: pl.Array[TP_SIZE, pl.Tensor[[TARGET_ROWS], pl.INT32]],
    draft_table: pl.Array[TP_SIZE, pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH, TABLE_DYN], pl.INT32]],
    draft_cos: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_ROPE_ROWS_DYN, ROPE_HALF], pl.FP32]],
    draft_sin: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_ROPE_ROWS_DYN, ROPE_HALF], pl.FP32]],
    draft_main_proj_weight: pl.Array[TP_SIZE, pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN]],
    draft_main_proj_scale: pl.Array[TP_SIZE, pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0]],
    draft_main_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[D], pl.BF16]],
    zero_prefill_tokens: pl.Array[TP_SIZE, pl.Tensor[[B_DYN], pl.INT64]],
    draft_embedding_weight: pl.Array[TP_SIZE, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    draft_hc_attn_fn: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32]],
    draft_hc_attn_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32]],
    draft_hc_attn_base: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32]],
    draft_attn_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16]],
    draft_wq_a: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN]],
    draft_wq_a_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, Q_LORA], pl.FP8E8M0]],
    draft_q_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA], pl.BF16]],
    draft_wq_b: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    draft_wq_b_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0]],
    draft_wkv: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN]],
    draft_wkv_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0]],
    draft_kv_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, HEAD_DIM], pl.BF16]],
    draft_attn_sink: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_H], pl.FP32]],
    draft_wo_a: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN]],
    draft_wo_a_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // MX_GROUP, O_LORA], pl.FP8E8M0]],
    draft_wo_b: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN]],
    draft_wo_b_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0]],
    draft_hc_ffn_fn: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32]],
    draft_hc_ffn_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32]],
    draft_hc_ffn_base: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32]],
    draft_ffn_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16]],
    draft_gate_weight: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS, D], pl.BF16]],
    draft_correction_bias: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS], pl.FP32]],
    draft_routed_w13: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8]],
    draft_routed_w13_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, D // MX_GROUP * (2 * W2_K)], pl.FP8E8M0]],
    draft_routed_w2: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8]],
    draft_routed_w2_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, W2_K // MX_GROUP * D], pl.FP8E8M0]],
    draft_shared_w1: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN]],
    draft_shared_w1_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER_LOCAL], pl.FP8E8M0]],
    draft_shared_w2: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN]],
    draft_shared_w2_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, W2_K // MX_GROUP, D], pl.FP8E8M0]],
    draft_shared_w3: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN]],
    draft_shared_w3_scale: pl.Array[TP_SIZE, pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER_LOCAL], pl.FP8E8M0]],
    markov_final_norm_weight: pl.Array[TP_SIZE, pl.Tensor[[D], pl.BF16]],
    markov_lm_head_weight: pl.Array[TP_SIZE, pl.Tensor[[D, VOCAB_PER_TP], pl.BF16]],
    markov_markov_w1: pl.Array[TP_SIZE, pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16]],
    markov_markov_w2: pl.Array[TP_SIZE, pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16]],
    markov_confidence_weight: pl.Array[TP_SIZE, pl.Tensor[[1, D + MARKOV_RANK], pl.FP32]],
    state_tokens: pl.InOut[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]]],
    state_meta: pl.InOut[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]]],
    window_cache_pool: pl.InOut[pl.Array[TP_SIZE, pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    compressed_cache_pool: pl.InOut[pl.Array[TP_SIZE, pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]]],
    index_cache_pool: pl.InOut[pl.Array[TP_SIZE, pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]]],
    index_cache_scale_pool: pl.InOut[pl.Array[TP_SIZE, pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]]],
    state_cache_pool: pl.InOut[pl.Array[TP_SIZE, pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]]],
    draft_window_cache: pl.InOut[pl.Array[TP_SIZE, pl.Tensor[[DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    active_widths: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT32]]],
    x_hc: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[PADDED_ROWS, HC_MULT, D], pl.FP32]]],
    pre_mix: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[PADDED_ROWS, HC_MULT], pl.FP32]]],
    position_ids: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[PADDED_ROWS], pl.INT32]]],
    request_ids: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[PADDED_ROWS], pl.INT32]]],
    window_slots: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[PADDED_ROWS], pl.INT64]]],
    window_indices: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[PADDED_ROWS, WINDOW], pl.INT32]]],
    c2a_slots: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[PADDED_ROWS], pl.INT64]]],
    c1a_slots: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[PADDED_ROWS], pl.INT64]]],
    query_starts: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH + 1], pl.INT32]]],
    target_hidden_padded: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]]],
    target_sampled_ids: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[TARGET_ROWS, SAMPLED_IDS_PAD], pl.INT32]]],
    accepted_ids: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH, DECODE_SEQ], pl.INT32]]],
    accepted_counts: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT32]]],
    num_sampled: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT32]]],
    last_sampled: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT64]]],
    anchor_ids: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT64]]],
    first_query_positions: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT32]]],
    context_slots: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH * DECODE_SEQ], pl.INT64]]],
    context_rope_cos: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH * DECODE_SEQ, ROPE_HALF], pl.FP32]]],
    context_rope_sin: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH * DECODE_SEQ, ROPE_HALF], pl.FP32]]],
    query_rope_cos: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, ROPE_HALF], pl.FP32]]],
    query_rope_sin: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, ROPE_HALF], pl.FP32]]],
    draft_head_hidden: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16]]],
    draft_ids: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.INT32]]],
    confidences: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[B_DYN, DSPARK_QUERY_WIDTH], pl.FP32]]],
    committed: pl.Out[pl.Array[TP_SIZE, pl.Tensor[[DECODE_BATCH], pl.INT32]]],
    latency_replay: pl.constexpr = False,
):
    """Run verified DSpark decode unless explicitly specialized for a latency replay."""
    engram_kv_buf = pld.alloc_window_buffer([ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], dtype=pl.BF16)
    engram_signal_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    mesh_window_buf = pld.alloc_window_buffer([MESH_WINDOW_ROWS, D], dtype=pl.BF16)
    mesh_signal_buf = pld.alloc_window_buffer([MESH_SIGNAL_ROWS, 32], dtype=pl.INT32)
    sample_logits_buffer = pld.alloc_window_buffer([PADDED_ROWS, VOCAB], dtype=pl.BF16)
    sample_logits_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    markov_logits_window_buf = pld.alloc_window_buffer([LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    markov_logits_done_buf = pld.alloc_window_buffer([DSPARK_QUERY_WIDTH * TP_SIZE, 1], dtype=pl.INT32)
    target_winners_buf = pld.alloc_window_buffer([TARGET_ROWS * TP_SIZE, WINNER_WORDS], dtype=pl.INT32)
    markov_winners_buf = pld.alloc_window_buffer([DSPARK_QUERY_WIDTH * TP_SIZE, WINNER_WORDS], dtype=pl.INT32)
    engram_kv_window = pld.window(engram_kv_buf, [ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], dtype=pl.BF16)
    engram_signal = pld.window(engram_signal_buf, [TP_SIZE, 1], dtype=pl.INT32)
    mesh_window = pld.window(mesh_window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
    mesh_signal = pld.window(mesh_signal_buf, [MESH_SIGNAL_ROWS, 32], dtype=pl.INT32)
    sampling_logits_window = pld.window(sample_logits_buffer, [PADDED_ROWS, VOCAB], dtype=pl.BF16)
    sampling_logits_done = pld.window(sample_logits_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    markov_logits_window = pld.window(markov_logits_window_buf, [LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    markov_logits_done = pld.window(markov_logits_done_buf, [DSPARK_QUERY_WIDTH * TP_SIZE, 1], dtype=pl.INT32)
    target_winners = pld.window(target_winners_buf, [TARGET_ROWS * TP_SIZE, WINNER_WORDS], dtype=pl.INT32)
    markov_winners = pld.window(markov_winners_buf, [DSPARK_QUERY_WIDTH * TP_SIZE, WINNER_WORDS], dtype=pl.INT32)
    with pld.spmd(TP_SIZE):
        rank = pld.rank_idx()
        decode_fwd_rank(
            slot_ids[rank], generations[rank], target_embedding_weight[rank], target_window_table[rank],
            target_c2a_table[rank], target_c1a_table[rank],
            engram_token_map[rank], engram_multipliers[rank], engram_primes[rank], engram_offsets[rank],
            engram_scales, engram_payload, engram_wkv[rank],
            engram_wkv_scale[rank], engram_weight[rank], hc_attn_fn[rank], hc_attn_scale[rank],
            hc_attn_base[rank], attn_norm_weight[rank], wq_a[rank], wq_a_scale[rank],
            q_norm_weight[rank], wq_b[rank], wq_b_scale[rank],
            wkv[rank], wkv_scale[rank], kv_norm_weight[rank],
            attn_sink[rank], wo_a[rank], wo_a_scale[rank], wo_b[rank],
            wo_b_scale[rank], freqs_cos[rank], freqs_sin[rank], c2a_index_block_table[rank],
            c1a_index_block_table[rank], c2a_compressor_wkv[rank], c2a_compressor_wgate[rank], c1a_compressor_wkv[rank],
            state_block_table[rank], compressor_norm_weight[rank], index_wk[rank], index_norm_weight[rank],
            index_wq_b[rank], index_wq_b_scale[rank], index_weights_proj[rank], hc_ffn_fn[rank],
            hc_ffn_scale[rank], hc_ffn_base[rank], ffn_norm_weight[rank], gate_weight[rank],
            correction_bias[rank], routed_w13[rank], routed_w13_scale[rank], routed_w2[rank],
            routed_w2_scale[rank], shared_w1[rank], shared_w1_scale[rank], shared_w2[rank],
            shared_w2_scale[rank], shared_w3[rank], shared_w3_scale[rank], final_norm_weight[rank],
            lm_head_weight[rank], sampling_temperatures[rank], sampling_top_ks[rank], sampling_top_ps[rank],
            sampling_seeds[rank], draft_table[rank], draft_cos[rank],
            draft_sin[rank], draft_main_proj_weight[rank], draft_main_proj_scale[rank],
            draft_main_norm_weight[rank], zero_prefill_tokens[rank], draft_embedding_weight[rank],
            draft_hc_attn_fn[rank], draft_hc_attn_scale[rank], draft_hc_attn_base[rank],
            draft_attn_norm_weight[rank], draft_wq_a[rank],
            draft_wq_a_scale[rank], draft_q_norm_weight[rank], draft_wq_b[rank],
            draft_wq_b_scale[rank], draft_wkv[rank],
            draft_wkv_scale[rank], draft_kv_norm_weight[rank],
            draft_attn_sink[rank], draft_wo_a[rank],
            draft_wo_a_scale[rank], draft_wo_b[rank], draft_wo_b_scale[rank],
            draft_hc_ffn_fn[rank], draft_hc_ffn_scale[rank], draft_hc_ffn_base[rank], draft_ffn_norm_weight[rank],
            draft_gate_weight[rank], draft_correction_bias[rank], draft_routed_w13[rank], draft_routed_w13_scale[rank],
            draft_routed_w2[rank], draft_routed_w2_scale[rank], draft_shared_w1[rank], draft_shared_w1_scale[rank], draft_shared_w2[rank],
            draft_shared_w2_scale[rank], draft_shared_w3[rank], draft_shared_w3_scale[rank], markov_final_norm_weight[rank],
            markov_lm_head_weight[rank], markov_markov_w1[rank], markov_markov_w2[rank], markov_confidence_weight[rank],
            mesh_window, mesh_signal, markov_logits_window, markov_logits_done,
            sampling_logits_window, sampling_logits_done, target_winners, markov_winners, engram_kv_window, engram_signal,
            state_tokens[rank], state_meta[rank],
            window_cache_pool[rank], compressed_cache_pool[rank], index_cache_pool[rank], index_cache_scale_pool[rank],
            state_cache_pool[rank], draft_window_cache[rank], active_widths[rank], x_hc[rank],
            pre_mix[rank], position_ids[rank], request_ids[rank], window_slots[rank],
            window_indices[rank], c2a_slots[rank],
            c1a_slots[rank], query_starts[rank], target_hidden_padded[rank], target_sampled_ids[rank],
            accepted_ids[rank], accepted_counts[rank], num_sampled[rank],
            last_sampled[rank], anchor_ids[rank], first_query_positions[rank], context_slots[rank],
            context_rope_cos[rank], context_rope_sin[rank],
            query_rope_cos[rank], query_rope_sin[rank],
            draft_head_hidden[rank], draft_ids[rank], confidences[rank], committed[rank], rank, latency_replay,
        )


def _torch_dtype(dtype):
    values = {
        pl.BF16: torch.bfloat16,
        pl.FP32: torch.float32,
        pl.FP8E4M3FN: torch.float8_e4m3fn,
        pl.FP8E8M0: torch.float8_e8m0fnu,
        pl.INT16: torch.int16,
        pl.INT32: torch.int32,
        pl.INT64: torch.int64,
        pl.UINT8: torch.uint8,
    }
    return values[dtype]


def validate_table_capacities(target_window_table, draft_table):
    """Check the circular tables can retain history during a full verification step."""
    for name, table, minimum in (
        ("target_window_table", target_window_table, MIN_WINDOW_TABLE_PAGES),
        ("draft_table", draft_table, MIN_DRAFT_TABLE_PAGES),
    ):
        if table.shape[-1] < minimum:
            raise ValueError(f"{name} needs at least {minimum} pages per request, got {table.shape[-1]}")


def build_tensor_specs(active_requests=1, *, start_pos=2, decode_steps=1, greedy=GREEDY_DECODE):
    """Build a recurrent DSpark decode fixture with room for every dispatch."""
    import inspect

    import torch
    from pypto.ir.param_info import block_nz_shape

    from golden import TensorSpec
    from golden.spec import SparseZero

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
    window_pages = max(MIN_WINDOW_TABLE_PAGES, min(prefix_pages, (WINDOW + ROWS + BLOCK_SIZE - 2) // BLOCK_SIZE + 1))
    extents = {
        B_DYN.name: DECODE_BATCH,
        T_DYN.name: PADDED_ROWS,
        WINDOW_TABLE_DYN.name: window_pages,
        state_ops.TABLE_DYN.name: window_pages,
        ORI_BLOCKS_DYN.name: DECODE_BATCH * window_pages,
        FWD_ORI_BLOCKS_DYN.name: FLASH.num_hidden_layers * DECODE_BATCH * window_pages,
        FWD_CMP_BLOCKS_DYN.name: COMPRESSED_SOURCE_UNITS * DECODE_BATCH * prefix_pages,
        FWD_INDEX_BLOCKS_DYN.name: COMPRESSED_SOURCE_UNITS * DECODE_BATCH * prefix_pages,
        FWD_STATE_BLOCKS_DYN.name: C2A_SOURCE_COUNT * DECODE_BATCH,
        FWD_C2A_TABLE_DYN.name: prefix_pages,
        FWD_C1A_TABLE_DYN.name: prefix_pages,
        ROPE_ROWS_DYN.name: limit,
        DRAFT_ROPE_ROWS_DYN.name: limit,
    }
    entry = decode_fwd_lowlat

    def page_table(pages):
        ids = torch.arange(DECODE_BATCH * pages, dtype=torch.int32)
        return ids.reshape(DECODE_BATCH, pages).repeat(TP_SIZE, 1, 1)

    prefix_table = page_table(prefix_pages)
    window_table = page_table(window_pages)
    target_cos, target_sin = prepare_forward_rope_tables(limit)
    initial = {
        "slot_ids": -1,
        "target_window_table": window_table,
        "target_c2a_table": prefix_table,
        "target_c1a_table": prefix_table,
        "c1a_index_block_table": prefix_table,
        "c2a_index_block_table": prefix_table,
        "state_block_table": page_table(1),
        "draft_table": window_table[:, None].repeat(1, DSPARK_DRAFT_LAYERS, 1, 1),
        "freqs_cos": target_cos.unsqueeze(0).expand(TP_SIZE, -1, -1, -1),
        "freqs_sin": target_sin.unsqueeze(0).expand(TP_SIZE, -1, -1, -1),
        "draft_cos": 1.0,
        "draft_main_norm_weight": 1.0,
        "markov_final_norm_weight": 1.0,
        "final_norm_weight": 1.0,
        "sampling_temperatures": torch.full((TP_SIZE, TARGET_ROWS), 0.0 if greedy else 0.7),
        "sampling_seeds": torch.arange(DECODE_BATCH, dtype=torch.int32).repeat_interleave(DECODE_SEQ).repeat(TP_SIZE, 1),
        "engram_token_map": torch.arange(VOCAB, dtype=torch.int32).repeat(TP_SIZE, 1),
        "engram_multipliers": torch.arange(1, 2 * NGRAM_SIZE + 1).reshape(1, 2, NGRAM_SIZE).repeat(TP_SIZE, 1, 1),
        "engram_primes": ENGRAM_ROWS,
        "engram_offsets": 0,
    }
    if start_pos > 2:
        initial.update(index_cache_pool=0x21, index_cache_scale_pool=1.0)
    aliases = {
        "markov_lm_head_weight": "lm_head_weight",
    }
    specs = {}
    for name, param in inspect.signature(entry._func).parameters.items():
        if name in ("engram_scales", "engram_payload") or param.annotation is pl.constexpr:
            continue
        array = param.annotation
        ann = array.dtype
        if name in aliases:
            source = specs[aliases[name]]
            specs[name] = TensorSpec(name, source.shape, source.dtype, init_value=source.init_value, resident="stacked")
            continue
        shape = [d if isinstance(d, int) else extents[d.name] for d in ann.shape]
        dtype = _torch_dtype(ann.dtype)
        if ann.layout == pl.NZ:
            shape = block_nz_shape(shape, dtype)
        shape = [array.extent, *shape]
        if PACKED_REUSE and name == "compressor_norm_weight":
            # Keep the four host gains canonical. Golden appends the dense
            # projection banks once, when uploading the resident input.
            specs[name] = TensorSpec(
                name, [TP_SIZE, mla_reuse_weights.GAIN_ROWS * HEAD_DIM], dtype, resident="stacked",
                upload_shape=shape, pack_for_upload=mla_reuse_weights.pack_for_upload,
            )
            continue
        value = initial.get(name)
        if name == "draft_window_cache" or (start_pos > 2 and name in ("window_cache_pool", "compressed_cache_pool")):
            def cache_init(shape=tuple(shape), compressed=name == "compressed_cache_pool"):
                payload = (0x21 if compressed else 0x20) if start_pos > 2 else 0
                storage = torch.full(shape, payload, dtype=torch.uint8)
                _, factors = unpack_quantized_cache(storage, compressed)
                factors.fill_(1.0)
                return storage

            value = cache_init
        if value is None and dtype == torch.float8_e8m0fnu:
            value = 1.0
        if 'routed_w' in name and value is None:
            value = SparseZero(shape, dtype)
        specs[name] = TensorSpec(name, shape, dtype, init_value=value, resident="stacked")

    for name in ("slot_ids", "generations", "state_meta", "state_tokens"):
        specs[name].init_value = specs[name].create_tensor()
    specs["slot_ids"].init_value[:, :active_requests] = torch.arange(active_requests, dtype=torch.int32)
    specs["generations"].init_value[:, :active_requests] = 1
    meta = specs["state_meta"].init_value[:, :active_requests]
    meta[..., state_ops.STATE_VALID] = 1
    meta[..., state_ops.STATE_GENERATION] = 1
    meta[..., state_ops.STATE_ANCHOR] = start_pos
    meta[..., state_ops.STATE_COMMITTED] = start_pos
    meta[..., state_ops.STATE_DRAFT_COUNT] = ROWS - 1
    meta[..., state_ops.STATE_LIMIT] = limit
    meta[..., STATE_ENGRAM_HISTORY_START:state_ops.STATE_META_WIDTH] = -1
    first_rejected = 1 if greedy else 0
    specs["state_tokens"].init_value[:, :active_requests, first_rejected + 1] = 1
    for offset in range(ROWS - 1):
        start = state_ops.STATE_PROPOSAL_START + offset * VOCAB
        meta[..., start + int(offset == first_rejected)] = torch.tensor(1.0).view(torch.int32)

    validate_table_capacities(specs["target_window_table"], specs["draft_table"])
    return [specs[name] for name in entry.param_names if name in specs]


def verify_accepted_tokens(outputs, active_requests=1):
    """Check the emitted prefix against the target decisions before decoding any text."""
    widths = outputs["active_widths"]
    for rank in range(widths.shape[0]):
        for request in range(active_requests):
            width = int(widths[rank, request])
            if not 0 <= width <= ROWS:
                raise ValueError(f"Invalid active width {width} on rank {rank}, request {request}")
            start = request * ROWS
            decisions = outputs["target_sampled_ids"][rank, start:start + width, :2]
            expected = []
            for token, decision in decisions.tolist():
                if not 0 <= token < VOCAB:
                    raise ValueError(f"Invalid target token {token} on rank {rank}, request {request}")
                expected.append(token)
                if token == FLASH.eos_token_id or decision != 1:
                    break
            count = int(outputs["accepted_counts"][rank, request])
            emitted = outputs["accepted_ids"][rank, request, :count].tolist()
            if count != len(expected) or emitted != expected:
                raise ValueError(f"Target prefix mismatch on rank {rank}, request {request}: {emitted} vs {expected}")
            if expected and int(outputs["last_sampled"][rank, request]) != expected[-1]:
                raise ValueError(f"Target boundary mismatch on rank {rank}, request {request}")


def verify_decode_state_outputs(outputs, active_requests=1, start_pos=2, *, greedy=False, latency_replay=False):
    """Check the published state of each smoke-fixture request on every rank."""
    meta = outputs["state_meta"][:, :active_requests]
    tokens = outputs["state_tokens"][:, :active_requests]
    drafts = outputs["draft_ids"][:, :active_requests]
    accepted = outputs["accepted_counts"][:, :active_requests]
    confidences = outputs["confidences"][:, :active_requests]
    # The batch-one stochastic fixture starts with a one-hot EOS proposal.
    # Predict retirement from the draw independently of the device validity bit.
    terminal = not greedy and not latency_replay and golden_uniform(0, start_pos, ACCEPT_STREAM) < 1 / VOCAB
    checks = (
        ("valid", meta[..., state_ops.STATE_VALID] == int(not terminal)),
        ("committed", outputs["committed"][:, :active_requests] == int(not terminal)),
        ("draft count", meta[..., state_ops.STATE_DRAFT_COUNT] == (0 if terminal else DSPARK_QUERY_WIDTH)),
        ("accepted count", (accepted >= 1) & (accepted <= ROWS)),
        ("anchor", meta[..., state_ops.STATE_ANCHOR] == start_pos + accepted),
        ("committed position", meta[..., state_ops.STATE_COMMITTED] == start_pos + accepted),
        ("saved anchor token", tokens[..., 0] == outputs["last_sampled"][:, :active_requests]),
        ("draft token range", (drafts >= 0) & (drafts < VOCAB)),
        ("draft confidences", (confidences >= 0) & (confidences <= 1)),
    )
    for field, valid in checks:
        if not valid.all():
            raise ValueError(f"decode smoke failed for {field} at {valid.logical_not().nonzero().tolist()}")
    probs = meta[..., state_ops.STATE_PROPOSAL_START:].view(torch.float32).unflatten(-1, (DSPARK_QUERY_WIDTH, VOCAB))
    if terminal:
        verify_accepted_tokens(outputs, active_requests)
        torch.testing.assert_close(accepted, torch.ones_like(accepted), rtol=0, atol=0)
        torch.testing.assert_close(tokens[..., 0], torch.full_like(tokens[..., 0], FLASH.eos_token_id), rtol=0, atol=0)
        # A retired slot retains its initial proposals. Markov must not overwrite them.
        initial = torch.zeros_like(tokens[..., 1:])
        initial[..., 0] = FLASH.eos_token_id
        torch.testing.assert_close(tokens[..., 1:], initial, rtol=0, atol=0)
        expected = torch.zeros_like(probs).scatter_(-1, initial.unsqueeze(-1), 1.0)
        torch.testing.assert_close(probs, expected, rtol=0, atol=0)
    elif not (tokens[..., 1:1 + DSPARK_QUERY_WIDTH] == drafts).all():
        raise ValueError("decode smoke failed for saved draft tokens")
    if latency_replay:
        torch.testing.assert_close(accepted, torch.full_like(accepted, REPLAY_TOKENS), rtol=0, atol=0)
        ids = outputs["accepted_ids"][:, :active_requests, :REPLAY_TOKENS]
        expected_ids = torch.zeros_like(ids)
        expected_ids[..., 1 if greedy else 0] = 1
        boundary = outputs["target_sampled_ids"][:, REPLAY_TOKENS - 1:active_requests * ROWS:ROWS, 0]
        expected_ids[..., -1] = boundary
        torch.testing.assert_close(outputs["last_sampled"][:, :active_requests], boundary, check_dtype=False, rtol=0, atol=0)
        torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    if greedy:
        if not latency_replay:
            torch.testing.assert_close(accepted, torch.full_like(accepted, 2), rtol=0, atol=0)
        sampled = outputs["last_sampled"][:, :active_requests]
        torch.testing.assert_close(sampled, torch.zeros_like(sampled), rtol=0, atol=0)
        if not latency_replay and "accepted_ids" in outputs:
            accepted_ids = outputs["accepted_ids"][:, :active_requests, :2]
            torch.testing.assert_close(accepted_ids, torch.zeros_like(accepted_ids), rtol=0, atol=0)
        torch.testing.assert_close(drafts, torch.zeros_like(drafts), rtol=0, atol=0)
        expected = torch.zeros_like(probs)
        expected[..., 0] = 1
        if COMPACT_GREEDY_PROPOSALS:
            if not (meta[..., state_ops.STATE_PROPOSAL_FORMAT] == state_ops.PROPOSAL_POINT_MASS).all():
                raise ValueError("Greedy proposals are missing the point-mass state tag")
            probs = expected
        torch.testing.assert_close(probs, expected, rtol=0, atol=0)
    elif not terminal:
        # The zero-weight fixture emits uniform proposals, replacing the initial one-hot distributions.
        torch.testing.assert_close(probs, torch.full_like(probs, 1 / VOCAB), rtol=1e-4, atol=0,
                                   msg="Stored proposals differ from the expected uniform smoke distribution")
    totals = probs.sum(dim=-1)
    torch.testing.assert_close(totals, torch.ones_like(totals), rtol=1e-4, atol=0)

    def check_replicated(field, values, *, rtol=0, atol=0):
        torch.testing.assert_close(values, values[:1].expand_as(values), rtol=rtol, atol=atol,
                                   msg=f"{field} differs from rank 0")

    for field in ("committed", "accepted_counts", "last_sampled", "draft_ids"):
        check_replicated(field, outputs[field][:, :active_requests])
    if "accepted_ids" in outputs:
        for request, count in enumerate(accepted[0].tolist()):
            check_replicated("accepted_ids", outputs["accepted_ids"][:, request, :count])
    check_replicated("state_tokens", tokens[..., :1 + DSPARK_QUERY_WIDTH])
    for field in ("STATE_VALID", "STATE_GENERATION", "STATE_ANCHOR", "STATE_COMMITTED", "STATE_DRAFT_COUNT", "STATE_LIMIT"):
        check_replicated(field, meta[..., getattr(state_ops, field)])
    check_replicated("confidences", confidences, rtol=1e-4, atol=1e-6)
    check_replicated("stored proposals", probs, rtol=1e-4, atol=1e-6)

    if greedy or terminal:
        return

    # With uniform proposals the FP32 threshold directly indexes the vocabulary.
    for request, count in enumerate(accepted[0].tolist()):
        first = start_pos + count
        draws = [golden_uniform(request, first + step, PROPOSAL_STREAM) for step in range(DSPARK_QUERY_WIDTH)]
        expected = (torch.tensor(draws, dtype=torch.float32) * VOCAB).long().clamp_max(VOCAB - 1)
        torch.testing.assert_close(drafts[0, request].long(), expected, rtol=0, atol=0,
                                   msg=f"Unexpected draft tokens for request {request}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--start-pos", type=int, default=2, help="committed prefix length in the fixture")
    parser.add_argument("--spec-tokens", type=int, choices=(5, 7), default=DSPARK_QUERY_WIDTH)
    parser.add_argument("--lowlat-fixed-five", action="store_true",
                        help="TP8 latency replay only. Force five of seven drafts plus one target token, ignoring rejection and EOS.")
    parser.add_argument("--routed-layout", choices=("native", "nz"), default="native")
    parser.add_argument("--fuse-qb-topk", action="store_true", help="Run Q-B and full attention TopK in one mixed kernel")
    parser.add_argument("--tp", type=int, choices=(2, 4, 8), default=TP_SIZE)
    parser.add_argument("--num-routed-experts", type=int, default=N_EXPERTS)
    parser.add_argument("--draft-routed-experts", type=int, default=DRAFT_EXPERTS)
    parser.add_argument("--weight-bank-size", type=int, choices=(1, FLASH.num_hidden_layers), default=WEIGHT_BANK_SIZE)
    parser.add_argument("--draft-weight-bank-size", type=int, choices=(1, DSPARK_DRAFT_LAYERS), default=DRAFT_WEIGHT_BANK_SIZE)
    parser.add_argument("-d", "--device", default=",".join(map(str, range(TP_SIZE))))
    parser.add_argument("--engram-storage", "--engram-lookup", choices=("host", "device"), default=ENGRAM_STORAGE)
    parser.add_argument("--engram-table-rows", type=int, default=ENGRAM_ROWS)
    parser.add_argument("--greedy", action="store_true", help="compile greedy decode and use zero temperatures in the smoke fixture")
    parser.add_argument("--compact-greedy-proposals", action="store_true", help="store greedy proposals as point masses")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--enable-chip-swimlane", type=int, default=0, choices=range(5))
    args = parser.parse_args()
    if args.compact_greedy_proposals and not args.greedy:
        parser.error("--compact-greedy-proposals requires --greedy")
    devices = tuple(int(value) for value in args.device.split(","))
    if args.execution_mode:
        parser.error("DSpark decode requires A5 hardware")
    if len(devices) != TP_SIZE or len(set(devices)) != TP_SIZE or min(devices) < 0:
        parser.error(f"need {TP_SIZE} distinct non-negative device IDs")
    from pypto.ir import DistributedConfig

    from golden import run
    from golden.runner import _bench_enabled, _resident_loop_sizes

    from .engram import zero_engram_window_sources

    config = dict(
        backend_type="a5", execution_mode=False,
        enable_chip_swimlane=args.enable_chip_swimlane,
        distributed_config=DistributedConfig(device_ids=list(devices), num_sub_workers=0),
        ring_heap=(2 * 1024**3, 2 * 1024**3, 1024**3, 512 * 1024**2), ring_dep_pool=131072,
    )
    decode_steps = sum(_resident_loop_sizes()) if _bench_enabled() else 1
    specs = build_tensor_specs(start_pos=args.start_pos, decode_steps=decode_steps, greedy=args.greedy)
    if args.lowlat_fixed_five:
        print("[DSPARK] Latency replay accepts 5/7 drafts plus one target token. EOS does not stop replay.")
    verify_outputs = not args.compile_only and not _bench_enabled()
    if verify_outputs:
        inputs = {spec.name: spec for spec in specs}
        query = inputs["state_tokens"].init_value.clone()
    with zero_engram_window_sources(len(devices), ENGRAM_SHARD_ROWS, compile_only=args.compile_only) as sources:
        result = run(
            a5_default_runtime="host_build_graph",
            fn=decode_fwd_lowlat,
            constexpr={"latency_replay": args.lowlat_fixed_five},
            specs=specs,
            golden_fn=None,
            return_tensors=verify_outputs,
            config=config,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            window_sources=sources,
            window_memory_source=ENGRAM_STORAGE,
            persistent=True,
        )
    if not result.passed:
        raise SystemExit(result.error or 1)
    if verify_outputs:
        if result.tensors is None:
            raise RuntimeError("Decode smoke output readback is missing")
        if "accepted_ids" not in result.tensors:
            raise RuntimeError("Decode smoke accepted_ids readback is missing")
        if not args.lowlat_fixed_five:
            verify_accepted_tokens(result.tensors)
        # The new anchor has not yet been processed by the target.
        counts = result.tensors["accepted_counts"]
        history = result.tensors["state_meta"][..., STATE_ENGRAM_HISTORY_START:state_ops.STATE_META_WIDTH]
        for rank, count in enumerate(counts[:, 0].tolist()):
            expected = torch.full_like(history[rank, 0], -1)
            tail = query[rank, 0, :count].flip(0)[:state_ops.STATE_ENGRAM_HISTORY_WIDTH]
            expected[:tail.numel()] = tail
            torch.testing.assert_close(history[rank, 0], expected, rtol=0, atol=0)
        verify_decode_state_outputs(
            result.tensors, start_pos=args.start_pos, greedy=args.greedy, latency_replay=args.lowlat_fixed_five,
        )
        print("[DSPARK] Recurrent state and draft publication checks passed.", flush=True)
