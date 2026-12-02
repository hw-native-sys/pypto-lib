# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compact single-query request entry using the shared low-latency operators."""

import pypto.language as pl
import pypto.language.distributed as pld

from .decode_prepare import pack_x_hc_rows
from .tp_embedding import tp_lookup_embedding
from .native_decode import (
    B,
    BLOCK_SIZE,
    CSA_CMP_MAX_BLOCKS,
    CSA_CMP_STORAGE_BLOCK_SIZE,
    CSA_COMPRESS_RATIO,
    CSA_IDX_CACHE_MAX_BLOCKS,
    CSA_IDX_HEAD_DIM,
    CSA_IDX_N_HEADS,
    CSA_INNER_OUT_DIM,
    CSA_INNER_STATE_BLOCK_SIZE,
    CSA_INNER_STATE_DIM,
    CSA_INNER_STATE_MAX_BLOCKS,
    CSA_MAIN_OUT_DIM,
    CSA_MAIN_STATE_BLOCK_SIZE,
    CSA_MAIN_STATE_DIM,
    CSA_MAIN_STATE_MAX_BLOCKS,
    CSA_NUM_LAYERS,
    CSA_OPROJ_REDUCE_ROWS,
    D,
    DSPARK_MAIN_HIDDEN_DIM,
    EMBED_VOCAB_PER_TP,
    FWD_CSA_CMP_BLOCK_NUM_DYN,
    FWD_CSA_STATE_BLOCK_NUM_DYN,
    FWD_HCA_CMP_BLOCK_NUM_DYN,
    FWD_HCA_STATE_BLOCK_NUM_DYN,
    FWD_IDX_BLOCK_NUM_DYN,
    FWD_INNER_STATE_BLOCK_NUM_DYN,
    FWD_NUM_LAYERS,
    FWD_ORI_BLOCK_NUM_DYN,
    GROUP_LOGIT_ROWS,
    H,
    HCA_CMP_MAX_BLOCKS,
    HCA_CMP_STORAGE_BLOCK_SIZE,
    HCA_COMPRESS_RATIO,
    HCA_COMPRESS_STATE_BLOCK_SIZE,
    HCA_COMPRESS_STATE_DIM,
    HCA_COMPRESS_STATE_MAX_BLOCKS,
    HCA_MAIN_OUT_DIM,
    HCA_NUM_LAYERS,
    HC_DIM,
    HC_MULT,
    HEAD_DIM,
    LM_HEAD_TP_SIZE,
    LM_HEAD_VOCAB,
    MAX_LOGIT_ROWS,
    MAX_SEQ_LEN,
    MIX_HC,
    MOE_BANKS,
    MOE_INTER,
    N_BANK,
    N_CACHE_GROUPS,
    N_EXPERTS,
    N_RANKS,
    ORI_TABLE_MAX_BLOCKS,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    REDUCE_WINDOW_ROWS,
    ROPE_HEAD_DIM,
    SAMPLED_IDS_PAD,
    SWA_WIN,
    T,
    TOK_O_COLS,
    TOK_Q_ROWS,
    TOPK,
    VOCAB,
    VOCAB_PER_TP,
    build_decode_metadata,
    clear_embedding_signals,
    decode_fwd,
)


@pl.jit(auto_scope=False)
def l2_decode_fwd(
    embed_weight: pl.Tensor[[EMBED_VOCAB_PER_TP, D], pl.BF16],
    hc_attn_fn: pl.Tensor[[FWD_NUM_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[FWD_NUM_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[FWD_NUM_LAYERS * MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[FWD_NUM_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[FWD_NUM_LAYERS * D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[FWD_NUM_LAYERS * Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[FWD_NUM_LAYERS * H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[FWD_NUM_LAYERS * D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[FWD_NUM_LAYERS * Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[FWD_NUM_LAYERS * HEAD_DIM], pl.BF16],
    kv_cache: pl.InOut[pl.Tensor[[FWD_ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    attn_sink: pl.Tensor[[FWD_NUM_LAYERS * H], pl.FP32],
    wo_b_scale: pl.Tensor[[FWD_NUM_LAYERS * D], pl.FP32],
    wo_a_shard: pl.Tensor[[FWD_NUM_LAYERS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[FWD_NUM_LAYERS * D, O_LORA], pl.INT8],
    hca_cmp_wkv: pl.Tensor[[HCA_NUM_LAYERS * HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_wgate: pl.Tensor[[HCA_NUM_LAYERS * HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_ape: pl.Tensor[[HCA_NUM_LAYERS * HCA_COMPRESS_RATIO, HCA_MAIN_OUT_DIM], pl.FP32],
    hca_cmp_norm_w: pl.Tensor[[HCA_NUM_LAYERS * HEAD_DIM], pl.BF16],
    hca_compress_state: pl.InOut[
        pl.Tensor[
            [FWD_HCA_STATE_BLOCK_NUM_DYN, HCA_COMPRESS_STATE_BLOCK_SIZE, HCA_COMPRESS_STATE_DIM], pl.FP32
        ]
    ],
    csa_cmp_wkv: pl.Tensor[[CSA_NUM_LAYERS * CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_wgate: pl.Tensor[[CSA_NUM_LAYERS * CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_ape: pl.Tensor[[CSA_NUM_LAYERS * CSA_COMPRESS_RATIO, CSA_MAIN_OUT_DIM], pl.FP32],
    csa_cmp_norm_w: pl.Tensor[[CSA_NUM_LAYERS * HEAD_DIM], pl.BF16],
    csa_compress_state: pl.InOut[
        pl.Tensor[[FWD_CSA_STATE_BLOCK_NUM_DYN, CSA_MAIN_STATE_BLOCK_SIZE, CSA_MAIN_STATE_DIM], pl.FP32]
    ],
    csa_idx_wq_b: pl.Tensor[[CSA_NUM_LAYERS * Q_LORA, CSA_IDX_N_HEADS * CSA_IDX_HEAD_DIM], pl.INT8],
    csa_idx_wq_b_scale: pl.Tensor[[CSA_NUM_LAYERS * CSA_IDX_N_HEADS * CSA_IDX_HEAD_DIM], pl.FP32],
    csa_weights_proj: pl.Tensor[[CSA_NUM_LAYERS * D, CSA_IDX_N_HEADS], pl.BF16],
    csa_hadamard_idx: pl.Tensor[[CSA_NUM_LAYERS * CSA_IDX_HEAD_DIM, CSA_IDX_HEAD_DIM], pl.BF16],
    csa_inner_wkv: pl.Tensor[[CSA_NUM_LAYERS * CSA_INNER_OUT_DIM, D], pl.BF16],
    csa_inner_wgate: pl.Tensor[[CSA_NUM_LAYERS * CSA_INNER_OUT_DIM, D], pl.BF16],
    csa_inner_ape: pl.Tensor[[CSA_NUM_LAYERS * CSA_COMPRESS_RATIO, CSA_INNER_OUT_DIM], pl.FP32],
    csa_inner_norm_w: pl.Tensor[[CSA_NUM_LAYERS * CSA_IDX_HEAD_DIM], pl.BF16],
    csa_inner_compress_state: pl.InOut[
        pl.Tensor[[FWD_INNER_STATE_BLOCK_NUM_DYN, CSA_INNER_STATE_BLOCK_SIZE, CSA_INNER_STATE_DIM], pl.FP32]
    ],
    hca_cmp_kv: pl.InOut[
        pl.Tensor[[FWD_HCA_CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]
    ],
    csa_cmp_kv: pl.InOut[
        pl.Tensor[[FWD_CSA_CMP_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]
    ],
    idx_kv_cache: pl.InOut[
        pl.Tensor[[FWD_IDX_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, CSA_IDX_HEAD_DIM], pl.INT8]
    ],
    idx_kv_scale: pl.InOut[pl.Tensor[[FWD_IDX_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32]],
    hc_ffn_fn: pl.Tensor[[FWD_NUM_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[FWD_NUM_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[FWD_NUM_LAYERS * MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[FWD_NUM_LAYERS * D], pl.BF16],
    gate_w: pl.Tensor[[FWD_NUM_LAYERS * N_EXPERTS, D], pl.FP32],
    gate_bias: pl.Tensor[[FWD_NUM_LAYERS * N_EXPERTS], pl.FP32],
    tid2eid: pl.Tensor[[FWD_NUM_LAYERS * VOCAB, TOPK], pl.INT32],
    routed_w1: pl.Tensor[[MOE_BANKS * N_BANK, MOE_INTER, D], pl.INT8],
    routed_w1_scale: pl.Tensor[[MOE_BANKS * N_BANK, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[MOE_BANKS * N_BANK, MOE_INTER, D], pl.INT8],
    routed_w3_scale: pl.Tensor[[MOE_BANKS * N_BANK, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[MOE_BANKS * N_BANK, D, MOE_INTER], pl.INT8],
    routed_w2_scale: pl.Tensor[[MOE_BANKS * N_BANK, D], pl.FP32],
    freqs_cos: pl.Tensor[[2, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[2, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    block_table: pl.Tensor[[B, ORI_TABLE_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    hca_compress_state_block_table: pl.Tensor[[B, HCA_COMPRESS_STATE_MAX_BLOCKS], pl.INT32],
    csa_compress_state_block_table: pl.Tensor[[B, CSA_MAIN_STATE_MAX_BLOCKS], pl.INT32],
    csa_inner_compress_state_block_table: pl.Tensor[[B, CSA_INNER_STATE_MAX_BLOCKS], pl.INT32],
    hca_cmp_block_table: pl.Tensor[[B, HCA_CMP_MAX_BLOCKS], pl.INT32],
    csa_cmp_block_table: pl.Tensor[[B, CSA_CMP_MAX_BLOCKS], pl.INT32],
    idx_block_table: pl.Tensor[[B, CSA_IDX_CACHE_MAX_BLOCKS], pl.INT32],
    block_counts: pl.Tensor[[B, N_CACHE_GROUPS], pl.INT32],
    input_ids: pl.Tensor[[T], pl.INT64],
    hc_head_fn: pl.Tensor[[HC_MULT, HC_DIM], pl.FP32],
    hc_head_scale: pl.Tensor[[1], pl.FP32],
    hc_head_base: pl.Tensor[[HC_MULT], pl.FP32],
    final_norm_w: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[MAX_LOGIT_ROWS], pl.FP32],
    sampling_top_ks: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    sampling_seeds: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    sampling_positions: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    pre_hc_hidden_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    dspark_target_hidden_out: pl.Out[pl.Tensor[[T, DSPARK_MAIN_HIDDEN_DIM], pl.BF16]],
    x_out: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, LM_HEAD_VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    reduce_window: pld.DistributedTensor[[REDUCE_WINDOW_ROWS, D], pl.FP32],
    reduce_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    local_moe_ready: pld.DistributedTensor[[2, 32], pl.INT32],
    oproj_reduce_window: pld.DistributedTensor[[CSA_OPROJ_REDUCE_ROWS, D], pl.FP32],
    oproj_reduce_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    oproj_sync_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    tok_q_window: pld.DistributedTensor[[TOK_Q_ROWS, HEAD_DIM], pl.BF16],
    tok_q_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    tok_o_window: pld.DistributedTensor[[T, TOK_O_COLS], pl.BF16],
    tok_o_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    idx_owned_window: pld.DistributedTensor[[12, 512], pl.INT32],
    idx_owned_ready: pld.DistributedTensor[[12, 32], pl.INT32],
    embed_window: pld.DistributedTensor[[T, D], pl.BF16],
    embed_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    lm_head_hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    lm_head_hidden_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    lm_head_logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, LM_HEAD_VOCAB], pl.FP32],
    lm_head_logits_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    num_tokens_per_owner: pl.Tensor[[N_RANKS], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
) -> pl.Tensor[[T, D], pl.BF16]:
    ori_slot_mapping = pl.create_tensor([T], dtype=pl.INT64)
    swa_slot_mapping = pl.create_tensor([T], dtype=pl.INT64)
    swa_indices = pl.create_tensor([T, SWA_WIN], dtype=pl.INT32)
    swa_lens = pl.create_tensor([T], dtype=pl.INT32)
    hca_cmp_slot_mapping = pl.create_tensor([T], dtype=pl.INT64)
    hca_state_slot_mapping = pl.create_tensor([T], dtype=pl.INT64)
    csa_cmp_slot_mapping = pl.create_tensor([T], dtype=pl.INT64)
    csa_idx_slot_mapping = pl.create_tensor([T], dtype=pl.INT64)
    csa_state_slot_mapping = pl.create_tensor([T], dtype=pl.INT64)
    csa_inner_state_slot_mapping = pl.create_tensor([T], dtype=pl.INT64)
    build_decode_metadata(
        position_ids,
        kv_seq_lens,
        block_table,
        hca_cmp_block_table,
        csa_cmp_block_table,
        idx_block_table,
        hca_compress_state_block_table,
        csa_compress_state_block_table,
        csa_inner_compress_state_block_table,
        block_counts,
        ori_slot_mapping,
        swa_slot_mapping,
        swa_indices,
        swa_lens,
        hca_cmp_slot_mapping,
        hca_state_slot_mapping,
        csa_cmp_slot_mapping,
        csa_idx_slot_mapping,
        csa_state_slot_mapping,
        csa_inner_state_slot_mapping,
    )
    embed_hidden = pl.create_tensor([T, D], dtype=pl.BF16)
    tp_lookup_embedding(
        input_ids,
        embed_weight,
        embed_hidden,
        embed_window,
        embed_signal,
        my_rank,
        pl.const(1, pl.INT32),
        defer_clear=True,
    )
    x_hc = pl.create_tensor([T, HC_MULT, D], dtype=pl.FP32)
    pack_x_hc_rows(embed_hidden, x_hc)
    result, _moe_cleanup, _oproj_cleanup, _lm_cleanup = decode_fwd(
        hc_attn_fn,
        hc_attn_scale,
        hc_attn_base,
        attn_norm_w,
        wq_a,
        wq_b,
        wq_b_scale,
        wkv,
        gamma_cq,
        gamma_ckv,
        kv_cache,
        attn_sink,
        wo_b_scale,
        wo_a_shard,
        wo_b_shard,
        hca_cmp_wkv,
        hca_cmp_wgate,
        hca_cmp_ape,
        hca_cmp_norm_w,
        hca_compress_state,
        csa_cmp_wkv,
        csa_cmp_wgate,
        csa_cmp_ape,
        csa_cmp_norm_w,
        csa_compress_state,
        csa_idx_wq_b,
        csa_idx_wq_b_scale,
        csa_weights_proj,
        csa_hadamard_idx,
        csa_inner_wkv,
        csa_inner_wgate,
        csa_inner_ape,
        csa_inner_norm_w,
        csa_inner_compress_state,
        hca_cmp_kv,
        csa_cmp_kv,
        idx_kv_cache,
        idx_kv_scale,
        hc_ffn_fn,
        hc_ffn_scale,
        hc_ffn_base,
        norm_w,
        gate_w,
        gate_bias,
        tid2eid,
        routed_w1,
        routed_w1_scale,
        routed_w3,
        routed_w3_scale,
        routed_w2,
        routed_w2_scale,
        freqs_cos,
        freqs_sin,
        x_hc,
        position_ids,
        kv_seq_lens,
        hca_compress_state_block_table,
        csa_compress_state_block_table,
        csa_inner_compress_state_block_table,
        hca_cmp_block_table,
        csa_cmp_block_table,
        idx_block_table,
        ori_slot_mapping,
        swa_slot_mapping,
        swa_indices,
        swa_lens,
        hca_cmp_slot_mapping,
        hca_state_slot_mapping,
        csa_cmp_slot_mapping,
        csa_idx_slot_mapping,
        csa_state_slot_mapping,
        csa_inner_state_slot_mapping,
        input_ids,
        hc_head_fn,
        hc_head_scale,
        hc_head_base,
        final_norm_w,
        lm_head_weight,
        logit_row_indices,
        sampling_temperatures,
        sampling_top_ks,
        sampling_seeds,
        sampling_positions,
        pre_hc_hidden_out,
        dspark_target_hidden_out,
        x_out,
        logits,
        sampled_ids,
        reduce_window,
        reduce_signal,
        local_moe_ready,
        oproj_reduce_window,
        oproj_reduce_signal,
        oproj_sync_signal,
        tok_q_window,
        tok_q_signal,
        tok_o_window,
        tok_o_signal,
        idx_owned_window,
        idx_owned_ready,
        lm_head_hidden_window,
        lm_head_hidden_done,
        lm_head_logits_window,
        lm_head_logits_done,
        num_tokens_per_owner,
        my_rank,
        position_ids,  # The single-token specialization cannot select owned CSA.
    )
    clear_embedding_signals(result, embed_signal)
    return result


@pl.jit.host
def l3_decode_fwd(
    embed_weight: pl.Tensor[[N_RANKS, EMBED_VOCAB_PER_TP, D], pl.BF16],
    hc_attn_fn: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * HEAD_DIM], pl.BF16],
    kv_cache: pl.InOut[pl.Tensor[[N_RANKS, FWD_ORI_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    attn_sink: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * H], pl.FP32],
    wo_b_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.FP32],
    wo_a_shard: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b_shard: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D, O_LORA], pl.INT8],
    hca_cmp_wkv: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_wgate: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_ape: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HCA_COMPRESS_RATIO, HCA_MAIN_OUT_DIM], pl.FP32],
    hca_cmp_norm_w: pl.Tensor[[N_RANKS, HCA_NUM_LAYERS * HEAD_DIM], pl.BF16],
    hca_compress_state: pl.InOut[
        pl.Tensor[
            [N_RANKS, FWD_HCA_STATE_BLOCK_NUM_DYN, HCA_COMPRESS_STATE_BLOCK_SIZE, HCA_COMPRESS_STATE_DIM],
            pl.FP32,
        ]
    ],
    csa_cmp_wkv: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_wgate: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_ape: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_COMPRESS_RATIO, CSA_MAIN_OUT_DIM], pl.FP32],
    csa_cmp_norm_w: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * HEAD_DIM], pl.BF16],
    csa_compress_state: pl.InOut[
        pl.Tensor[
            [N_RANKS, FWD_CSA_STATE_BLOCK_NUM_DYN, CSA_MAIN_STATE_BLOCK_SIZE, CSA_MAIN_STATE_DIM], pl.FP32
        ]
    ],
    csa_idx_wq_b: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * Q_LORA, CSA_IDX_N_HEADS * CSA_IDX_HEAD_DIM], pl.INT8],
    csa_idx_wq_b_scale: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_IDX_N_HEADS * CSA_IDX_HEAD_DIM], pl.FP32],
    csa_weights_proj: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * D, CSA_IDX_N_HEADS], pl.BF16],
    csa_hadamard_idx: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_IDX_HEAD_DIM, CSA_IDX_HEAD_DIM], pl.BF16],
    csa_inner_wkv: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_INNER_OUT_DIM, D], pl.BF16],
    csa_inner_wgate: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_INNER_OUT_DIM, D], pl.BF16],
    csa_inner_ape: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_COMPRESS_RATIO, CSA_INNER_OUT_DIM], pl.FP32],
    csa_inner_norm_w: pl.Tensor[[N_RANKS, CSA_NUM_LAYERS * CSA_IDX_HEAD_DIM], pl.BF16],
    csa_inner_compress_state: pl.InOut[
        pl.Tensor[
            [N_RANKS, FWD_INNER_STATE_BLOCK_NUM_DYN, CSA_INNER_STATE_BLOCK_SIZE, CSA_INNER_STATE_DIM], pl.FP32
        ]
    ],
    hca_cmp_kv: pl.InOut[
        pl.Tensor[[N_RANKS, FWD_HCA_CMP_BLOCK_NUM_DYN, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]
    ],
    csa_cmp_kv: pl.InOut[
        pl.Tensor[[N_RANKS, FWD_CSA_CMP_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]
    ],
    idx_kv_cache: pl.InOut[
        pl.Tensor[[N_RANKS, FWD_IDX_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, CSA_IDX_HEAD_DIM], pl.INT8]
    ],
    idx_kv_scale: pl.InOut[
        pl.Tensor[[N_RANKS, FWD_IDX_BLOCK_NUM_DYN, CSA_CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32]
    ],
    hc_ffn_fn: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * D], pl.BF16],
    gate_w: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_EXPERTS, D], pl.FP32],
    gate_bias: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * N_EXPERTS], pl.FP32],
    tid2eid: pl.Tensor[[N_RANKS, FWD_NUM_LAYERS * VOCAB, TOPK], pl.INT32],
    routed_w1: pl.Tensor[[N_RANKS, MOE_BANKS * N_BANK, MOE_INTER, D], pl.INT8],
    routed_w1_scale: pl.Tensor[[N_RANKS, MOE_BANKS * N_BANK, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_RANKS, MOE_BANKS * N_BANK, MOE_INTER, D], pl.INT8],
    routed_w3_scale: pl.Tensor[[N_RANKS, MOE_BANKS * N_BANK, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_RANKS, MOE_BANKS * N_BANK, D, MOE_INTER], pl.INT8],
    routed_w2_scale: pl.Tensor[[N_RANKS, MOE_BANKS * N_BANK, D], pl.FP32],
    freqs_cos: pl.Tensor[[N_RANKS, 2, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[N_RANKS, 2, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    block_table: pl.Tensor[[N_RANKS, B, ORI_TABLE_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[N_RANKS, T], pl.INT32],
    kv_seq_lens: pl.Tensor[[N_RANKS, B], pl.INT32],
    hca_compress_state_block_table: pl.Tensor[[N_RANKS, B, HCA_COMPRESS_STATE_MAX_BLOCKS], pl.INT32],
    csa_compress_state_block_table: pl.Tensor[[N_RANKS, B, CSA_MAIN_STATE_MAX_BLOCKS], pl.INT32],
    csa_inner_compress_state_block_table: pl.Tensor[[N_RANKS, B, CSA_INNER_STATE_MAX_BLOCKS], pl.INT32],
    hca_cmp_block_table: pl.Tensor[[N_RANKS, B, HCA_CMP_MAX_BLOCKS], pl.INT32],
    csa_cmp_block_table: pl.Tensor[[N_RANKS, B, CSA_CMP_MAX_BLOCKS], pl.INT32],
    idx_block_table: pl.Tensor[[N_RANKS, B, CSA_IDX_CACHE_MAX_BLOCKS], pl.INT32],
    block_counts: pl.Tensor[[N_RANKS, B, N_CACHE_GROUPS], pl.INT32],
    input_ids: pl.Tensor[[N_RANKS, T], pl.INT64],
    hc_head_fn: pl.Tensor[[N_RANKS, HC_MULT, HC_DIM], pl.FP32],
    hc_head_scale: pl.Tensor[[N_RANKS, 1], pl.FP32],
    hc_head_base: pl.Tensor[[N_RANKS, HC_MULT], pl.FP32],
    final_norm_w: pl.Tensor[[N_RANKS, D], pl.BF16],
    pre_hc_hidden_out: pl.Out[pl.Tensor[[N_RANKS, T, HC_MULT, D], pl.FP32]],
    dspark_target_hidden_out: pl.Out[pl.Tensor[[N_RANKS, T, DSPARK_MAIN_HIDDEN_DIM], pl.BF16]],
    lm_head_weight: pl.Tensor[[N_RANKS, VOCAB_PER_TP, D], pl.BF16],
    sampling_temperatures: pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS], pl.FP32],
    sampling_top_ks: pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS], pl.INT32],
    sampling_seeds: pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS], pl.INT32],
    sampling_positions: pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS], pl.INT32],
    hidden_out: pl.Out[pl.Tensor[[N_RANKS, T, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS, LM_HEAD_VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    num_tokens_per_owner: pl.Tensor[[N_RANKS], pl.INT32],
    logit_row_indices: pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS], pl.INT32],
):
    reduce_window_buf = pld.alloc_window_buffer([REDUCE_WINDOW_ROWS, D], dtype=pl.FP32)
    reduce_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    local_moe_ready_buf = pld.alloc_window_buffer([2, 32], dtype=pl.INT32)
    embed_window_buf = pld.alloc_window_buffer([T, D], dtype=pl.BF16)
    embed_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    oproj_reduce_buf = pld.alloc_window_buffer([CSA_OPROJ_REDUCE_ROWS, D], dtype=pl.FP32)
    oproj_reduce_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    oproj_sync_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    tok_q_window_buf = pld.alloc_window_buffer([TOK_Q_ROWS, HEAD_DIM], dtype=pl.BF16)
    tok_q_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    tok_o_window_buf = pld.alloc_window_buffer([T, TOK_O_COLS], dtype=pl.BF16)
    tok_o_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    idx_owned_window_buf = pld.alloc_window_buffer([12, 512], dtype=pl.INT32)
    idx_owned_ready_buf = pld.alloc_window_buffer([12, 32], dtype=pl.INT32)
    lm_head_hidden_window_buf = pld.alloc_window_buffer(GROUP_LOGIT_ROWS * D * 2)
    lm_head_logits_window_buf = pld.alloc_window_buffer(MAX_LOGIT_ROWS * LM_HEAD_VOCAB * 4)
    lm_head_hidden_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    lm_head_logits_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    for r in pl.range(pld.world_size()):
        reduce_window = pld.window(reduce_window_buf, [REDUCE_WINDOW_ROWS, D], dtype=pl.FP32)
        reduce_signal = pld.window(reduce_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        local_moe_ready = pld.window(local_moe_ready_buf, [2, 32], dtype=pl.INT32)
        embed_window = pld.window(embed_window_buf, [T, D], dtype=pl.BF16)
        embed_signal = pld.window(embed_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        oproj_reduce_window = pld.window(oproj_reduce_buf, [CSA_OPROJ_REDUCE_ROWS, D], dtype=pl.FP32)
        oproj_reduce_signal = pld.window(oproj_reduce_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        oproj_sync_signal = pld.window(oproj_sync_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        tok_q_window = pld.window(tok_q_window_buf, [TOK_Q_ROWS, HEAD_DIM], dtype=pl.BF16)
        tok_q_signal = pld.window(tok_q_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        tok_o_window = pld.window(tok_o_window_buf, [T, TOK_O_COLS], dtype=pl.BF16)
        tok_o_signal = pld.window(tok_o_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        idx_owned_window = pld.window(idx_owned_window_buf, [12, 512], dtype=pl.INT32)
        idx_owned_ready = pld.window(idx_owned_ready_buf, [12, 32], dtype=pl.INT32)
        lm_head_hidden_window = pld.window(lm_head_hidden_window_buf, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        lm_head_hidden_done = pld.window(lm_head_hidden_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        lm_head_logits_window = pld.window(
            lm_head_logits_window_buf, [MAX_LOGIT_ROWS, LM_HEAD_VOCAB], dtype=pl.FP32
        )
        lm_head_logits_done = pld.window(lm_head_logits_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        l2_decode_fwd(
            embed_weight[r],
            hc_attn_fn[r],
            hc_attn_scale[r],
            hc_attn_base[r],
            attn_norm_w[r],
            wq_a[r],
            wq_b[r],
            wq_b_scale[r],
            wkv[r],
            gamma_cq[r],
            gamma_ckv[r],
            kv_cache[r],
            attn_sink[r],
            wo_b_scale[r],
            wo_a_shard[r],
            wo_b_shard[r],
            hca_cmp_wkv[r],
            hca_cmp_wgate[r],
            hca_cmp_ape[r],
            hca_cmp_norm_w[r],
            hca_compress_state[r],
            csa_cmp_wkv[r],
            csa_cmp_wgate[r],
            csa_cmp_ape[r],
            csa_cmp_norm_w[r],
            csa_compress_state[r],
            csa_idx_wq_b[r],
            csa_idx_wq_b_scale[r],
            csa_weights_proj[r],
            csa_hadamard_idx[r],
            csa_inner_wkv[r],
            csa_inner_wgate[r],
            csa_inner_ape[r],
            csa_inner_norm_w[r],
            csa_inner_compress_state[r],
            hca_cmp_kv[r],
            csa_cmp_kv[r],
            idx_kv_cache[r],
            idx_kv_scale[r],
            hc_ffn_fn[r],
            hc_ffn_scale[r],
            hc_ffn_base[r],
            norm_w[r],
            gate_w[r],
            gate_bias[r],
            tid2eid[r],
            routed_w1[r],
            routed_w1_scale[r],
            routed_w3[r],
            routed_w3_scale[r],
            routed_w2[r],
            routed_w2_scale[r],
            freqs_cos[r],
            freqs_sin[r],
            block_table[r],
            position_ids[r],
            kv_seq_lens[r],
            hca_compress_state_block_table[r],
            csa_compress_state_block_table[r],
            csa_inner_compress_state_block_table[r],
            hca_cmp_block_table[r],
            csa_cmp_block_table[r],
            idx_block_table[r],
            block_counts[r],
            input_ids[r],
            hc_head_fn[r],
            hc_head_scale[r],
            hc_head_base[r],
            final_norm_w[r],
            lm_head_weight[r],
            logit_row_indices[r],
            sampling_temperatures[r],
            sampling_top_ks[r],
            sampling_seeds[r],
            sampling_positions[r],
            pre_hc_hidden_out[r],
            dspark_target_hidden_out[r],
            hidden_out[r],
            logits[r],
            sampled_ids[r],
            reduce_window,
            reduce_signal,
            local_moe_ready,
            oproj_reduce_window,
            oproj_reduce_signal,
            oproj_sync_signal,
            tok_q_window,
            tok_q_signal,
            tok_o_window,
            tok_o_signal,
            idx_owned_window,
            idx_owned_ready,
            embed_window,
            embed_signal,
            lm_head_hidden_window,
            lm_head_hidden_done,
            lm_head_logits_window,
            lm_head_logits_done,
            num_tokens_per_owner,
            r,
            device=r,
        )
