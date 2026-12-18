# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 DSpark recurrent decode stages for one tensor-parallel request."""

import pypto.language as pl
import pypto.language.distributed as pld

from .. import decode_metadata as state_ops
from ..comm_mesh import MESH_WINDOW_ROWS
from ..compressor import STATE_WIDTH
from ..config import (
    B_DYN,
    BLOCK_SIZE,
    COMPRESSED_CACHE_BYTES,
    COMPRESSED_POOL_UNIT_ROWS,
    DECODE_BATCH,
    DECODE_SEQ,
    DRAFT_EXPERTS,
    DRAFT_WEIGHT_BANK_SIZE,
    DSPARK_DRAFT_LAYERS,
    DSPARK_QUERY_WIDTH,
    FLASH,
    INDEX_CACHE_GROUP,
    LM_HEAD_TP_SIZE,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    MOE_INTER_LOCAL,
    MOE_TOKENS,
    MX_GROUP,
    N_EXPERTS,
    ORI_BLOCKS_DYN,
    ROUTED_W2_PANEL_BYTES,
    ROUTED_W2_PANELS,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W13_PANELS,
    STATE_CAPACITY,
    T_DYN,
    TABLE_DYN,
    TP_SIZE,
    VOCAB_PER_TP,
    W2_K,
    WEIGHT_BANK_SIZE,
    WINDOW_CACHE_BYTES,
)
from ..decode_fwd_lowlat import HC_MULT, PADDED_ROWS, TARGET_ROWS, WINDOW, D, _torch_dtype
from ..decode_metadata import (
    REJECTION_STATE_META_WIDTH,
    ROPE_HALF,
    STATE_TOKEN_WIDTH,
    WINDOW_TABLE_DYN,
    commit_drafts,
    decode_publish,
    prepare_rejection_proposals,
)
from ..decode_metadata import ROPE_ROWS_DYN as DRAFT_ROPE_ROWS_DYN
from ..dspark_drafter import MAIN_IN
from ..engram import ENGRAM_K, ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL
from ..hc import hc_head_norm, hc_head_norm_store
from ..lm_head import SAMPLED_IDS_PAD, VOCAB, clear_lm_head_signals
from ..markov import LOGIT_ROWS, MARKOV_RANK
from ..rope_tables import ROPE_ROWS_DYN
from ..target_layers import (
    C2A_SOURCE_COUNT,
    COMPRESSED_SOURCE_UNITS,
    DSPARK_MAIN_IN,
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
    KV_SOURCE_COUNT,
    MIX_HC,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    ROPE_DIM,
)
from .comm_mesh import clear_mesh_signals
from .decode_metadata import decode_accept, decode_prepare
from .dspark_drafter import CONTEXT_COLUMNS, dspark_drafter
from .engram import COLUMNS, MAP, N0, N1, fetch_ngrams
from .layout import DEFAULT_CAPACITY
from .lm_head import draft_head, sample_draft, sample_target, select_for_head, target_head
from .target_layers import decode_fwd


@pl.jit(auto_scope=False)
def decode_fwd_rank(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    target_embedding_weight: pl.Tensor[[FLASH.vocab_size, D], pl.BF16],
    target_window_table: pl.Tensor[[DECODE_BATCH, WINDOW_TABLE_DYN], pl.INT32],
    target_c2a_table: pl.Tensor[[DECODE_BATCH, FWD_C2A_TABLE_DYN], pl.INT32],
    target_c1a_table: pl.Tensor[[DECODE_BATCH, FWD_C1A_TABLE_DYN], pl.INT32],
    hash_params: pl.Tensor[[MAP], pl.INT32],
    e0: pl.Tensor[[N0, 256], pl.UINT8],
    s0: pl.Tensor[[N0, 8], pl.UINT8],
    e1: pl.Tensor[[N1, 256], pl.UINT8],
    s1: pl.Tensor[[N1, 8], pl.UINT8],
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
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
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
    routed_w13: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8
    ],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    routed_w2: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8
    ],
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
    sampling_positions: pl.Tensor[[TARGET_ROWS], pl.INT32],
    draft_table: pl.Tensor[[DSPARK_DRAFT_LAYERS, DECODE_BATCH, TABLE_DYN], pl.INT32],
    draft_cos: pl.Tensor[[DRAFT_ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    draft_sin: pl.Tensor[[DRAFT_ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    draft_main_proj_weight: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN],
    draft_main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    draft_main_norm_weight: pl.Tensor[[D], pl.BF16],
    zero_prefill_tokens: pl.Tensor[[B_DYN], pl.INT64],
    draft_embedding_weight: pl.Tensor[[FLASH.vocab_size, D], pl.BF16],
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
    draft_wo_a_scale: pl.Tensor[
        [DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // MX_GROUP, O_LORA], pl.FP8E8M0
    ],
    draft_wo_b: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    draft_wo_b_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0],
    draft_hc_ffn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    draft_hc_ffn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    draft_hc_ffn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    draft_ffn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    draft_gate_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS, D], pl.BF16],
    draft_correction_bias: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS], pl.FP32],
    draft_routed_w13: pl.Tensor[
        [DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES],
        pl.UINT8,
    ],
    draft_routed_w13_scale: pl.Tensor[
        [DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0
    ],
    draft_routed_w2: pl.Tensor[
        [DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8
    ],
    draft_routed_w2_scale: pl.Tensor[
        [DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0
    ],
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
    markov_logits_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    sampling_logits_window: pld.DistributedTensor[[PADDED_ROWS, VOCAB], pl.BF16],
    sampling_logits_done: pld.DistributedTensor[[LM_HEAD_TP_SIZE, 1], pl.INT32],
    engram_kv_window: pl.InOut[pld.DistributedTensor[[ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], pl.BF16]],
    lookup_window: pl.InOut[pld.DistributedTensor[[TP_SIZE * 32, COLUMNS], pl.BF16]],
    lookup_signal: pl.InOut[pld.DistributedTensor[[TP_SIZE, 32], pl.INT32]],
    engram_signal: pl.InOut[pld.DistributedTensor[[TP_SIZE, 1], pl.INT32]],
    state_tokens: pl.InOut[pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]
    ],
    index_cache_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0
        ]
    ],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    draft_window_cache: pl.InOut[
        pl.Tensor[[DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]
    ],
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
    full_distributions: pl.constexpr,
):
    """Verify one rank's draft block and publish its next proposals."""
    local_x_hc = pl.create_tensor([PADDED_ROWS, HC_MULT, D], dtype=pl.FP32)
    local_pre_mix = pl.create_tensor([PADDED_ROWS, HC_MULT], dtype=pl.FP32)
    local_position_ids = pl.create_tensor([PADDED_ROWS], dtype=pl.INT32)
    local_request_ids = pl.create_tensor([PADDED_ROWS], dtype=pl.INT32)
    local_window_slots = pl.create_tensor([PADDED_ROWS], dtype=pl.INT64)
    local_window_indices = pl.create_tensor([PADDED_ROWS, WINDOW], dtype=pl.INT32)
    local_c2a_slots = pl.create_tensor([PADDED_ROWS], dtype=pl.INT64)
    local_c1a_slots = pl.create_tensor([PADDED_ROWS], dtype=pl.INT64)
    local_query_starts = pl.create_tensor([DECODE_BATCH + 1], dtype=pl.INT32)
    local_target_hidden_padded = pl.create_tensor([PADDED_ROWS, DSPARK_MAIN_IN], dtype=pl.BF16)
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
    sample_row_indices = pl.create_tensor([PADDED_ROWS], dtype=pl.INT32)
    eng_rows, eng_codes = fetch_ngrams(
        state_tokens, state_meta, hash_params, e0, s0, e1, s1, lookup_window, lookup_signal, rank
    )
    decode_prepare(
        slot_ids,
        generations,
        state_tokens,
        state_meta,
        active_widths,
        target_embedding_weight,
        target_window_table,
        target_c2a_table,
        target_c1a_table,
        local_x_hc,
        local_pre_mix,
        local_position_ids,
        local_request_ids,
        local_window_slots,
        local_window_indices,
        local_c2a_slots,
        local_c1a_slots,
        local_query_starts,
        sample_row_indices,
        mesh_window,
        mesh_signal,
        rank,
    )
    # Device metadata masks unused verification rows in this fixed-capacity graph.
    decode_fwd(
        eng_rows,
        eng_codes,
        engram_wkv,
        engram_wkv_scale,
        engram_weight,
        engram_kv_window,
        engram_signal,
        local_x_hc,
        local_pre_mix,
        local_target_hidden_padded,
        hc_attn_fn,
        hc_attn_scale,
        hc_attn_base,
        attn_norm_weight,
        wq_a,
        q_norm_weight,
        wq_b,
        wkv,
        kv_norm_weight,
        attn_sink,
        wo_a,
        wo_a_scale,
        wo_b,
        freqs_cos,
        freqs_sin,
        local_window_slots,
        local_window_indices,
        window_cache_pool,
        compressed_cache_pool,
        local_request_ids,
        local_position_ids,
        index_cache_pool,
        index_cache_scale_pool,
        c2a_index_block_table,
        c1a_index_block_table,
        c2a_compressor_wkv,
        c2a_compressor_wgate,
        c1a_compressor_wkv,
        local_query_starts,
        state_block_table,
        state_cache_pool,
        compressor_norm_weight,
        local_c2a_slots,
        local_c1a_slots,
        index_wk,
        index_norm_weight,
        index_wq_b,
        index_weights_proj,
        hc_ffn_fn,
        hc_ffn_scale,
        hc_ffn_base,
        ffn_norm_weight,
        gate_weight,
        correction_bias,
        routed_w13,
        routed_w2,
        shared_w1,
        shared_w2,
        shared_w3,
        mesh_window,
        mesh_signal,
        pl.cast(TARGET_ROWS, pl.INT32),
        rank,
        wq_a_scale,
        wq_b_scale,
        wkv_scale,
        wo_b_scale,
        index_wq_b_scale,
        routed_w13_scale,
        routed_w2_scale,
        shared_w1_scale,
        shared_w2_scale,
        shared_w3_scale,
    )
    decode_publish(
        local_x_hc,
        local_pre_mix,
        local_target_hidden_padded,
        local_position_ids,
        local_request_ids,
        local_window_slots,
        local_window_indices,
        local_c2a_slots,
        local_c1a_slots,
        local_query_starts,
        x_hc,
        pre_mix,
        target_hidden_padded,
        position_ids,
        request_ids,
        window_slots,
        window_indices,
        c2a_slots,
        c1a_slots,
        query_starts,
    )
    sample_hidden = local_x_hc[:TARGET_ROWS, :, :]
    sample_pre_mix = local_pre_mix[:TARGET_ROWS, :]
    sample_normalized = pl.create_tensor([TARGET_ROWS, D], dtype=pl.BF16)
    hc_head_norm(
        sample_hidden, sample_pre_mix, final_norm_weight, sample_normalized, TARGET_ROWS, worker_limit=64
    )
    sample_rows = select_for_head(sample_normalized, sample_row_indices)
    proposals = pl.create_tensor([TARGET_ROWS, SAMPLED_IDS_PAD], dtype=pl.INT32)
    prepare_rejection_proposals(slot_ids, generations, active_widths, state_tokens, state_meta, proposals)
    # While the Cubes project the verification vocabulary, the Vector
    # lanes quantize the same eight captured rows used by the draft KV.
    context_bytes = pl.create_tensor([PADDED_ROWS, MAIN_IN], dtype=pl.FP8E4M3FN)
    context_codes = pl.create_tensor([1, PADDED_ROWS * (MAIN_IN // MX_GROUP)], dtype=pl.FP8E8M0)
    draft_columns = pl.create_tensor([PADDED_ROWS, CONTEXT_COLUMNS], dtype=pl.BF16)
    projection: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN, pl.NZ] = draft_main_proj_weight[:, :]
    if full_distributions:
        candidate_weights = pl.create_tensor([TARGET_ROWS, VOCAB], dtype=pl.FP32)
        with pl.spmd(32, name_hint="sample_verify", sync_start=True):
            sample_target(
                sample_rows,
                lm_head_weight,
                proposals,
                local_position_ids,
                sampling_temperatures,
                sampling_top_ks,
                sampling_top_ps,
                sampling_seeds,
                state_meta,
                local_target_hidden_padded,
                projection,
                draft_main_proj_scale,
                sampling_logits_window,
                sampling_logits_done,
                candidate_weights,
                target_sampled_ids,
                context_bytes,
                context_codes,
                draft_columns,
                rank,
                pl.cast(TP_SIZE, pl.INT32),
            )
    else:
        with pl.spmd(32, name_hint="verify_vocab", sync_start=True):
            target_head(
                sample_rows,
                lm_head_weight,
                proposals,
                local_position_ids,
                local_target_hidden_padded,
                projection,
                draft_main_proj_scale,
                sampling_logits_window,
                target_sampled_ids,
                context_bytes,
                context_codes,
                draft_columns,
                rank,
                pl.cast(TP_SIZE, pl.INT32),
            )
    markov_row_indices = pl.create_tensor([LOGIT_ROWS], dtype=pl.INT32)
    decode_accept(
        slot_ids,
        generations,
        active_widths,
        target_sampled_ids,
        state_tokens,
        state_meta,
        accepted_ids,
        accepted_counts,
        num_sampled,
        last_sampled,
        anchor_ids,
        first_query_positions,
        draft_table,
        draft_cos,
        draft_sin,
        context_slots,
        context_rope_cos,
        context_rope_sin,
        query_rope_cos,
        query_rope_sin,
        markov_row_indices,
    )
    draft_x_hc = pl.create_tensor([MOE_TOKENS, HC_MULT, D], dtype=pl.FP32)
    draft_pre_mix = pl.create_tensor([MOE_TOKENS, HC_MULT], dtype=pl.FP32)
    dspark_drafter(
        draft_columns,
        draft_main_norm_weight,
        num_sampled,
        last_sampled,
        zero_prefill_tokens,
        anchor_ids,
        first_query_positions,
        draft_table,
        context_slots,
        context_rope_cos,
        context_rope_sin,
        query_rope_cos,
        query_rope_sin,
        draft_embedding_weight,
        draft_hc_attn_fn,
        draft_hc_attn_scale,
        draft_hc_attn_base,
        draft_attn_norm_weight,
        draft_wq_a,
        draft_wq_a_scale,
        draft_q_norm_weight,
        draft_wq_b,
        draft_wq_b_scale,
        draft_wkv,
        draft_wkv_scale,
        draft_kv_norm_weight,
        draft_attn_sink,
        draft_wo_a,
        draft_wo_a_scale,
        draft_wo_b,
        draft_wo_b_scale,
        draft_window_cache,
        draft_hc_ffn_fn,
        draft_hc_ffn_scale,
        draft_hc_ffn_base,
        draft_ffn_norm_weight,
        draft_gate_weight,
        draft_correction_bias,
        draft_routed_w13,
        draft_routed_w13_scale,
        draft_routed_w2,
        draft_routed_w2_scale,
        draft_shared_w1,
        draft_shared_w1_scale,
        draft_shared_w2,
        draft_shared_w2_scale,
        draft_shared_w3,
        draft_shared_w3_scale,
        draft_x_hc,
        draft_pre_mix,
        markov_logits_window,
        markov_logits_done,
        mesh_window,
        mesh_signal,
        rank,
    )
    markov_batch = pl.tensor.dim(num_sampled, 0)
    markov_rows = markov_batch * DSPARK_QUERY_WIDTH
    markov_hidden = draft_x_hc[:markov_rows, :, :]
    markov_pre_mix = draft_pre_mix[:markov_rows, :]
    markov_flat_hidden = pl.reshape(draft_head_hidden, [markov_rows, D])
    markov_normalized = pl.create_tensor([markov_rows, D], dtype=pl.BF16)
    hc_head_norm_store(
        markov_hidden,
        markov_pre_mix,
        markov_final_norm_weight,
        markov_normalized,
        markov_flat_hidden,
        markov_rows,
        worker_limit=64,
    )
    selected_rows = select_for_head(markov_normalized, markov_row_indices)
    if full_distributions:
        weights = pl.create_tensor([DSPARK_QUERY_WIDTH, VOCAB], dtype=pl.FP32)
        with pl.spmd(32, name_hint="sampled_vocab", sync_start=True):
            sample_draft(
                markov_lm_head_weight,
                draft_head_hidden,
                markov_confidence_weight,
                sampling_temperatures,
                sampling_top_ks,
                selected_rows,
                anchor_ids,
                markov_markov_w1,
                markov_markov_w2,
                first_query_positions,
                sampling_top_ps,
                sampling_seeds,
                slot_ids,
                generations,
                markov_logits_window,
                markov_logits_done,
                state_meta,
                draft_ids,
                confidences,
                weights,
                rank,
                pl.cast(TP_SIZE, pl.INT32),
            )
    else:
        with pl.spmd(32, name_hint="propose_vocab", sync_start=True):
            draft_head(
                markov_lm_head_weight,
                draft_head_hidden,
                markov_confidence_weight,
                slot_ids,
                generations,
                selected_rows,
                anchor_ids,
                markov_markov_w1,
                markov_markov_w2,
                first_query_positions,
                markov_logits_window,
                state_meta,
                draft_ids,
                confidences,
                rank,
                pl.cast(TP_SIZE, pl.INT32),
            )
    commit_drafts(
        slot_ids,
        generations,
        draft_ids,
        state_tokens,
        state_meta,
        committed,
    )

    clear_mesh_signals(committed, mesh_signal)
    clear_mesh_signals(committed, engram_signal)
    clear_mesh_signals(committed, lookup_signal)
    clear_lm_head_signals(committed, sampling_logits_done, markov_logits_done)


@pl.jit.host
def decode_fwd_lowlat(
    slot_ids: pl.Tensor[[TP_SIZE, DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[TP_SIZE, DECODE_BATCH], pl.INT32],
    target_embedding_weight: pl.Tensor[[TP_SIZE, FLASH.vocab_size, D], pl.BF16],
    target_window_table: pl.Tensor[[TP_SIZE, DECODE_BATCH, WINDOW_TABLE_DYN], pl.INT32],
    target_c2a_table: pl.Tensor[[TP_SIZE, DECODE_BATCH, FWD_C2A_TABLE_DYN], pl.INT32],
    target_c1a_table: pl.Tensor[[TP_SIZE, DECODE_BATCH, FWD_C1A_TABLE_DYN], pl.INT32],
    hash_params: pl.Tensor[[TP_SIZE, MAP], pl.INT32],
    e0: pl.Tensor[[TP_SIZE, N0, 256], pl.UINT8],
    s0: pl.Tensor[[TP_SIZE, N0, 8], pl.UINT8],
    e1: pl.Tensor[[TP_SIZE, N1, 256], pl.UINT8],
    s1: pl.Tensor[[TP_SIZE, N1, 8], pl.UINT8],
    engram_wkv: pl.Tensor[[TP_SIZE, 2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[TP_SIZE, 2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0],
    engram_weight: pl.Tensor[[TP_SIZE, 2, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    freqs_cos: pl.Tensor[[TP_SIZE, 2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[TP_SIZE, 2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    c2a_index_block_table: pl.Tensor[[TP_SIZE, B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[TP_SIZE, B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[TP_SIZE, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c2a_compressor_wgate: pl.Tensor[[TP_SIZE, C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16],
    c1a_compressor_wkv: pl.Tensor[[TP_SIZE, D, HEAD_DIM], pl.BF16],
    state_block_table: pl.Tensor[[TP_SIZE, B_DYN, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[TP_SIZE, KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[TP_SIZE, INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16],
    index_norm_weight: pl.Tensor[[TP_SIZE, INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[TP_SIZE, INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[
        [TP_SIZE, INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0
    ],
    index_weights_proj: pl.Tensor[[TP_SIZE, INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16],
    hc_ffn_fn: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[
        [TP_SIZE, WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES],
        pl.UINT8,
    ],
    routed_w13_scale: pl.Tensor[
        [TP_SIZE, WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0
    ],
    routed_w2: pl.Tensor[
        [TP_SIZE, WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8
    ],
    routed_w2_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[TP_SIZE, WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0],
    final_norm_weight: pl.Tensor[[TP_SIZE, D], pl.BF16],
    lm_head_weight: pl.Tensor[[TP_SIZE, D, VOCAB_PER_TP], pl.BF16],
    sampling_temperatures: pl.Tensor[[TP_SIZE, TARGET_ROWS], pl.FP32],
    sampling_top_ks: pl.Tensor[[TP_SIZE, TARGET_ROWS], pl.INT32],
    sampling_top_ps: pl.Tensor[[TP_SIZE, TARGET_ROWS], pl.FP32],
    sampling_seeds: pl.Tensor[[TP_SIZE, TARGET_ROWS], pl.INT32],
    sampling_positions: pl.Tensor[[TP_SIZE, TARGET_ROWS], pl.INT32],
    draft_table: pl.Tensor[[TP_SIZE, DSPARK_DRAFT_LAYERS, DECODE_BATCH, TABLE_DYN], pl.INT32],
    draft_cos: pl.Tensor[[TP_SIZE, DRAFT_ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    draft_sin: pl.Tensor[[TP_SIZE, DRAFT_ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    draft_main_proj_weight: pl.Tensor[[TP_SIZE, MAIN_IN, D], pl.FP8E4M3FN],
    draft_main_proj_scale: pl.Tensor[[TP_SIZE, MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    draft_main_norm_weight: pl.Tensor[[TP_SIZE, D], pl.BF16],
    zero_prefill_tokens: pl.Tensor[[TP_SIZE, B_DYN], pl.INT64],
    draft_embedding_weight: pl.Tensor[[TP_SIZE, FLASH.vocab_size, D], pl.BF16],
    draft_hc_attn_fn: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    draft_hc_attn_scale: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    draft_hc_attn_base: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    draft_attn_norm_weight: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    draft_wq_a: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    draft_wq_a_scale: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, Q_LORA], pl.FP8E8M0],
    draft_q_norm_weight: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, Q_LORA], pl.BF16],
    draft_wq_b: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    draft_wq_b_scale: pl.Tensor[
        [TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0
    ],
    draft_wkv: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    draft_wkv_scale: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    draft_kv_norm_weight: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, HEAD_DIM], pl.BF16],
    draft_attn_sink: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, LOCAL_H], pl.FP32],
    draft_wo_a: pl.Tensor[
        [TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN
    ],
    draft_wo_a_scale: pl.Tensor[
        [TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // MX_GROUP, O_LORA], pl.FP8E8M0
    ],
    draft_wo_b: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    draft_wo_b_scale: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0],
    draft_hc_ffn_fn: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    draft_hc_ffn_scale: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    draft_hc_ffn_base: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    draft_ffn_norm_weight: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    draft_gate_weight: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS, D], pl.BF16],
    draft_correction_bias: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS], pl.FP32],
    draft_routed_w13: pl.Tensor[
        [
            TP_SIZE,
            DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS,
            ROUTED_W13_PANELS,
            2,
            D // 2,
            ROUTED_W13_PANEL_BYTES,
        ],
        pl.UINT8,
    ],
    draft_routed_w13_scale: pl.Tensor[
        [TP_SIZE, DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0
    ],
    draft_routed_w2: pl.Tensor[
        [TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, DRAFT_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES],
        pl.UINT8,
    ],
    draft_routed_w2_scale: pl.Tensor[
        [TP_SIZE, DRAFT_WEIGHT_BANK_SIZE * DRAFT_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0
    ],
    draft_shared_w1: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    draft_shared_w1_scale: pl.Tensor[
        [TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER_LOCAL], pl.FP8E8M0
    ],
    draft_shared_w2: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    draft_shared_w2_scale: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, W2_K // MX_GROUP, D], pl.FP8E8M0],
    draft_shared_w3: pl.Tensor[[TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    draft_shared_w3_scale: pl.Tensor[
        [TP_SIZE, DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER_LOCAL], pl.FP8E8M0
    ],
    markov_final_norm_weight: pl.Tensor[[TP_SIZE, D], pl.BF16],
    markov_lm_head_weight: pl.Tensor[[TP_SIZE, D, VOCAB_PER_TP], pl.BF16],
    markov_markov_w1: pl.Tensor[[TP_SIZE, VOCAB, MARKOV_RANK], pl.BF16],
    markov_markov_w2: pl.Tensor[[TP_SIZE, VOCAB, MARKOV_RANK], pl.BF16],
    markov_confidence_weight: pl.Tensor[[TP_SIZE, 1, D + MARKOV_RANK], pl.FP32],
    state_tokens: pl.InOut[pl.Tensor[[TP_SIZE, DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[TP_SIZE, DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32]],
    window_cache_pool: pl.InOut[
        pl.Tensor[[TP_SIZE, FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]
    ],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[
            [TP_SIZE, FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8
        ]
    ],
    index_cache_pool: pl.InOut[
        pl.Tensor[[TP_SIZE, FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [TP_SIZE, FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP],
            pl.FP8E8M0,
        ]
    ],
    state_cache_pool: pl.InOut[
        pl.Tensor[[TP_SIZE, FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]
    ],
    draft_window_cache: pl.InOut[
        pl.Tensor[[TP_SIZE, DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]
    ],
    active_widths: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH], pl.INT32]],
    x_hc: pl.Out[pl.Tensor[[TP_SIZE, PADDED_ROWS, HC_MULT, D], pl.FP32]],
    pre_mix: pl.Out[pl.Tensor[[TP_SIZE, PADDED_ROWS, HC_MULT], pl.FP32]],
    position_ids: pl.Out[pl.Tensor[[TP_SIZE, PADDED_ROWS], pl.INT32]],
    request_ids: pl.Out[pl.Tensor[[TP_SIZE, PADDED_ROWS], pl.INT32]],
    window_slots: pl.Out[pl.Tensor[[TP_SIZE, PADDED_ROWS], pl.INT64]],
    window_indices: pl.Out[pl.Tensor[[TP_SIZE, PADDED_ROWS, WINDOW], pl.INT32]],
    c2a_slots: pl.Out[pl.Tensor[[TP_SIZE, PADDED_ROWS], pl.INT64]],
    c1a_slots: pl.Out[pl.Tensor[[TP_SIZE, PADDED_ROWS], pl.INT64]],
    query_starts: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH + 1], pl.INT32]],
    target_hidden_padded: pl.Out[pl.Tensor[[TP_SIZE, T_DYN, DSPARK_MAIN_IN], pl.BF16]],
    target_sampled_ids: pl.Out[pl.Tensor[[TP_SIZE, TARGET_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    accepted_ids: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH, DECODE_SEQ], pl.INT32]],
    accepted_counts: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH], pl.INT32]],
    num_sampled: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH], pl.INT32]],
    last_sampled: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH], pl.INT64]],
    anchor_ids: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH], pl.INT64]],
    first_query_positions: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH], pl.INT32]],
    context_slots: pl.Out[pl.Tensor[[TP_SIZE, DSPARK_DRAFT_LAYERS, DECODE_BATCH * DECODE_SEQ], pl.INT64]],
    context_rope_cos: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH * DECODE_SEQ, ROPE_HALF], pl.FP32]],
    context_rope_sin: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH * DECODE_SEQ, ROPE_HALF], pl.FP32]],
    query_rope_cos: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH * DSPARK_QUERY_WIDTH, ROPE_HALF], pl.FP32]],
    query_rope_sin: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH * DSPARK_QUERY_WIDTH, ROPE_HALF], pl.FP32]],
    draft_head_hidden: pl.Out[pl.Tensor[[TP_SIZE, B_DYN, DSPARK_QUERY_WIDTH, D], pl.BF16]],
    draft_ids: pl.Out[pl.Tensor[[TP_SIZE, B_DYN, DSPARK_QUERY_WIDTH], pl.INT32]],
    confidences: pl.Out[pl.Tensor[[TP_SIZE, B_DYN, DSPARK_QUERY_WIDTH], pl.FP32]],
    committed: pl.Out[pl.Tensor[[TP_SIZE, DECODE_BATCH], pl.INT32]],
    full_distributions: pl.constexpr = True,
):
    """Run one complete recurrent DSpark L2 per rank."""
    target_window_table.bind_dynamic(2, WINDOW_TABLE_DYN)
    target_c2a_table.bind_dynamic(2, FWD_C2A_TABLE_DYN)
    target_c1a_table.bind_dynamic(2, FWD_C1A_TABLE_DYN)
    target_hidden_padded.bind_dynamic(1, T_DYN)
    freqs_cos.bind_dynamic(2, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(2, ROPE_ROWS_DYN)
    window_cache_pool.bind_dynamic(1, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(1, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(1, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(1, FWD_INDEX_BLOCKS_DYN)
    c2a_index_block_table.bind_dynamic(1, B_DYN)
    c2a_index_block_table.bind_dynamic(2, FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, B_DYN)
    c1a_index_block_table.bind_dynamic(2, FWD_C1A_TABLE_DYN)
    state_block_table.bind_dynamic(1, B_DYN)
    state_cache_pool.bind_dynamic(1, FWD_STATE_BLOCKS_DYN)
    draft_table.bind_dynamic(3, TABLE_DYN)
    draft_cos.bind_dynamic(1, DRAFT_ROPE_ROWS_DYN)
    draft_sin.bind_dynamic(1, DRAFT_ROPE_ROWS_DYN)
    zero_prefill_tokens.bind_dynamic(1, B_DYN)
    draft_window_cache.bind_dynamic(2, ORI_BLOCKS_DYN)
    draft_head_hidden.bind_dynamic(1, B_DYN)
    draft_ids.bind_dynamic(1, B_DYN)
    confidences.bind_dynamic(1, B_DYN)
    ng_win = pld.alloc_window_buffer([TP_SIZE * 32, COLUMNS], dtype=pl.BF16)
    ng_sig = pld.alloc_window_buffer([TP_SIZE, 32], dtype=pl.INT32)
    engram_kv_buf = pld.alloc_window_buffer([ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], dtype=pl.BF16)
    engram_signal_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    mesh_window_buf = pld.alloc_window_buffer([MESH_WINDOW_ROWS, D], dtype=pl.BF16)
    mesh_signal_buf = pld.alloc_window_buffer([TP_SIZE, 32], dtype=pl.INT32)
    sample_logits_buffer = pld.alloc_window_buffer([PADDED_ROWS, VOCAB], dtype=pl.BF16)
    sample_logits_done_buffer = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    markov_logits_window_buf = pld.alloc_window_buffer([LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    markov_logits_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        ng_data = pld.window(ng_win, [TP_SIZE * 32, COLUMNS], dtype=pl.BF16)
        ng_ready = pld.window(ng_sig, [TP_SIZE, 32], dtype=pl.INT32)
        engram_kv_window = pld.window(engram_kv_buf, [ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], dtype=pl.BF16)
        engram_signal = pld.window(engram_signal_buf, [TP_SIZE, 1], dtype=pl.INT32)
        mesh_window = pld.window(mesh_window_buf, [MESH_WINDOW_ROWS, D], dtype=pl.BF16)
        mesh_signal = pld.window(mesh_signal_buf, [TP_SIZE, 32], dtype=pl.INT32)
        sampling_logits_window = pld.window(sample_logits_buffer, [PADDED_ROWS, VOCAB], dtype=pl.BF16)
        sampling_logits_done = pld.window(sample_logits_done_buffer, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        markov_logits_window = pld.window(markov_logits_window_buf, [LOGIT_ROWS, VOCAB], dtype=pl.BF16)
        markov_logits_done = pld.window(markov_logits_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        decode_fwd_rank(
            slot_ids[rank],
            generations[rank],
            target_embedding_weight[rank],
            target_window_table[rank],
            target_c2a_table[rank],
            target_c1a_table[rank],
            hash_params[rank],
            e0[rank],
            s0[rank],
            e1[rank],
            s1[rank],
            engram_wkv[rank],
            engram_wkv_scale[rank],
            engram_weight[rank],
            hc_attn_fn[rank],
            hc_attn_scale[rank],
            hc_attn_base[rank],
            attn_norm_weight[rank],
            wq_a[rank],
            wq_a_scale[rank],
            q_norm_weight[rank],
            wq_b[rank],
            wq_b_scale[rank],
            wkv[rank],
            wkv_scale[rank],
            kv_norm_weight[rank],
            attn_sink[rank],
            wo_a[rank],
            wo_a_scale[rank],
            wo_b[rank],
            wo_b_scale[rank],
            freqs_cos[rank],
            freqs_sin[rank],
            c2a_index_block_table[rank],
            c1a_index_block_table[rank],
            c2a_compressor_wkv[rank],
            c2a_compressor_wgate[rank],
            c1a_compressor_wkv[rank],
            state_block_table[rank],
            compressor_norm_weight[rank],
            index_wk[rank],
            index_norm_weight[rank],
            index_wq_b[rank],
            index_wq_b_scale[rank],
            index_weights_proj[rank],
            hc_ffn_fn[rank],
            hc_ffn_scale[rank],
            hc_ffn_base[rank],
            ffn_norm_weight[rank],
            gate_weight[rank],
            correction_bias[rank],
            routed_w13[rank],
            routed_w13_scale[rank],
            routed_w2[rank],
            routed_w2_scale[rank],
            shared_w1[rank],
            shared_w1_scale[rank],
            shared_w2[rank],
            shared_w2_scale[rank],
            shared_w3[rank],
            shared_w3_scale[rank],
            final_norm_weight[rank],
            lm_head_weight[rank],
            sampling_temperatures[rank],
            sampling_top_ks[rank],
            sampling_top_ps[rank],
            sampling_seeds[rank],
            sampling_positions[rank],
            draft_table[rank],
            draft_cos[rank],
            draft_sin[rank],
            draft_main_proj_weight[rank],
            draft_main_proj_scale[rank],
            draft_main_norm_weight[rank],
            zero_prefill_tokens[rank],
            draft_embedding_weight[rank],
            draft_hc_attn_fn[rank],
            draft_hc_attn_scale[rank],
            draft_hc_attn_base[rank],
            draft_attn_norm_weight[rank],
            draft_wq_a[rank],
            draft_wq_a_scale[rank],
            draft_q_norm_weight[rank],
            draft_wq_b[rank],
            draft_wq_b_scale[rank],
            draft_wkv[rank],
            draft_wkv_scale[rank],
            draft_kv_norm_weight[rank],
            draft_attn_sink[rank],
            draft_wo_a[rank],
            draft_wo_a_scale[rank],
            draft_wo_b[rank],
            draft_wo_b_scale[rank],
            draft_hc_ffn_fn[rank],
            draft_hc_ffn_scale[rank],
            draft_hc_ffn_base[rank],
            draft_ffn_norm_weight[rank],
            draft_gate_weight[rank],
            draft_correction_bias[rank],
            draft_routed_w13[rank],
            draft_routed_w13_scale[rank],
            draft_routed_w2[rank],
            draft_routed_w2_scale[rank],
            draft_shared_w1[rank],
            draft_shared_w1_scale[rank],
            draft_shared_w2[rank],
            draft_shared_w2_scale[rank],
            draft_shared_w3[rank],
            draft_shared_w3_scale[rank],
            markov_final_norm_weight[rank],
            markov_lm_head_weight[rank],
            markov_markov_w1[rank],
            markov_markov_w2[rank],
            markov_confidence_weight[rank],
            mesh_window,
            mesh_signal,
            markov_logits_window,
            markov_logits_done,
            sampling_logits_window,
            sampling_logits_done,
            engram_kv_window,
            ng_data,
            ng_ready,
            engram_signal,
            state_tokens[rank],
            state_meta[rank],
            window_cache_pool[rank],
            compressed_cache_pool[rank],
            index_cache_pool[rank],
            index_cache_scale_pool[rank],
            state_cache_pool[rank],
            draft_window_cache[rank],
            active_widths[rank],
            x_hc[rank],
            pre_mix[rank],
            position_ids[rank],
            request_ids[rank],
            window_slots[rank],
            window_indices[rank],
            c2a_slots[rank],
            c1a_slots[rank],
            query_starts[rank],
            target_hidden_padded[rank],
            target_sampled_ids[rank],
            accepted_ids[rank],
            accepted_counts[rank],
            num_sampled[rank],
            last_sampled[rank],
            anchor_ids[rank],
            first_query_positions[rank],
            context_slots[rank],
            context_rope_cos[rank],
            context_rope_sin[rank],
            query_rope_cos[rank],
            query_rope_sin[rank],
            draft_head_hidden[rank],
            draft_ids[rank],
            confidences[rank],
            committed[rank],
            rank,
            full_distributions=full_distributions,
            device=rank,
        )


def build_tensor_specs(limit=DEFAULT_CAPACITY):
    """Describe the compiled ABI without allocating a checkpoint or KV tensors."""
    import inspect

    from pypto.ir.param_info import block_nz_shape

    from golden import TensorSpec

    # The physical pool and RoPE extents are upper bounds. Live positions,
    # index lengths and window slots come from each request's state_meta.
    if not 0 < limit <= FLASH.max_position_embeddings:
        raise ValueError(f"sequence capacity must be in [1, {FLASH.max_position_embeddings}]")
    prefix_pages = (limit + BLOCK_SIZE - 1) // BLOCK_SIZE
    window_pages = 3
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
    specs = {}
    for name, param in inspect.signature(decode_fwd_lowlat._func).parameters.items():
        annotation = param.annotation
        if annotation is pl.constexpr:
            continue
        shape = [n if isinstance(n, int) else extents[n.name] for n in annotation.shape]
        dtype = _torch_dtype(annotation.dtype)
        if annotation.layout == pl.NZ:
            shape = block_nz_shape(shape, dtype)
        specs[name] = TensorSpec(name, shape, dtype)
    return list(specs.values())
