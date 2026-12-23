# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""DeepSeek-V4 decode layer smoke: attention DP-N followed by MoE EP-N.

Each rank owns a local decode micro-batch for the selected attention stage.
The resulting per-rank hidden states feed the N-rank EP MoE path. The EP world
size is chosen with --ep (2/4/8, default 2), inherited from moe; see __main__.
"""

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig

from decode_swa import (
    B,
    BLOCK_SIZE,
    D,
    HC_DIM,
    HC_MULT,
    H,
    HEAD_DIM,
    MIX_HC,
    O_GROUPS,
    O_GROUP_IN,
    O_LORA,
    ORI_BLOCK_NUM,
    ORI_TABLE_MAX_BLOCKS,
    Q_LORA,
    ROPE_HEAD_DIM,
    T,
    WIN as SWA_WIN,
    attention_swa,
    build_tensor_specs as build_attention_tensor_specs,
    golden_attention_swa,
)
from decode_hca import (
    CMP_BLOCK_NUM as HCA_CMP_BLOCK_NUM,
    CMP_STORAGE_BLOCK_SIZE as HCA_CMP_STORAGE_BLOCK_SIZE,
    COMPRESS_RATIO as HCA_COMPRESS_RATIO,
    COMPRESS_STATE_BLOCK_NUM as HCA_COMPRESS_STATE_BLOCK_NUM,
    COMPRESS_STATE_BLOCK_SIZE as HCA_COMPRESS_STATE_BLOCK_SIZE,
    COMPRESS_STATE_DIM as HCA_COMPRESS_STATE_DIM,
    CMP_TABLE_BLOCKS_DYN as HCA_CMP_TABLE_BLOCKS_DYN,
    COMPRESS_STATE_MAX_BLOCKS_DYN as HCA_STATE_TABLE_BLOCKS_DYN,
    MAIN_OUT_DIM as HCA_MAIN_OUT_DIM,
    attention_hca,
    build_tensor_specs as build_hca_tensor_specs,
    golden_attention_hca,
)
from decode_csa import (
    CMP_BLOCK_NUM as CSA_CMP_BLOCK_NUM,
    CMP_TABLE_BLOCKS_DYN as CSA_CMP_TABLE_BLOCKS_DYN,
    HALF_ROPE,
    IDX_TABLE_BLOCKS_DYN as CSA_IDX_TABLE_BLOCKS_DYN,
    INNER_STATE_TABLE_BLOCKS_DYN as CSA_INNER_STATE_TABLE_BLOCKS_DYN,
    MAIN_STATE_TABLE_BLOCKS_DYN as CSA_MAIN_STATE_TABLE_BLOCKS_DYN,
    CMP_STORAGE_BLOCK_SIZE as CSA_CMP_STORAGE_BLOCK_SIZE,
    COMPRESS_RATIO as CSA_COMPRESS_RATIO,
    IDX_CACHE_BLOCK_NUM as CSA_IDX_CACHE_BLOCK_NUM,
    IDX_HEAD_DIM as CSA_IDX_HEAD_DIM,
    IDX_N_HEADS as CSA_IDX_N_HEADS,
    INNER_OUT_DIM as CSA_INNER_OUT_DIM,
    INNER_STATE_BLOCK_NUM as CSA_INNER_STATE_BLOCK_NUM,
    INNER_STATE_BLOCK_SIZE as CSA_INNER_STATE_BLOCK_SIZE,
    INNER_STATE_DIM as CSA_INNER_STATE_DIM,
    MAIN_OUT_DIM as CSA_MAIN_OUT_DIM,
    MAIN_STATE_BLOCK_NUM as CSA_MAIN_STATE_BLOCK_NUM,
    MAIN_STATE_BLOCK_SIZE as CSA_MAIN_STATE_BLOCK_SIZE,
    MAIN_STATE_DIM as CSA_MAIN_STATE_DIM,
    attention_csa,
    build_tensor_specs as build_csa_tensor_specs,
    golden_attention_csa,
)
from config import DECODE_START_POS, FLASH as MODEL_CONFIG
from decode_moe import (
    AUX_PAD,
    MOE_INTER,
    N_EXPERTS_GLOBAL,
    N_LOCAL,
    N_RANKS,
    N_ROUTES,
    RECV_MAX,
    TOPK,
    VOCAB,
    build_tensor_specs as build_moe_tensor_specs,
    clear_moe_signals,
    golden_moe,
    moe,
)


@pl.jit
def decode_layer(
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.BF16, pl.NZ],
    wq_b: pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    gamma_cq: pl.Tensor[[Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16],
    freqs_cos: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_HEAD_DIM], pl.BF16],
    cmp_freqs_cos: pl.Tensor[[B, HALF_ROPE], pl.FP32],
    cmp_freqs_sin: pl.Tensor[[B, HALF_ROPE], pl.FP32],
    block_table: pl.Tensor[[B, ORI_TABLE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    window_swa_indices: pl.Tensor[[T, SWA_WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[T], pl.INT32],
    swa_slot_mapping: pl.Tensor[[T], pl.INT64],
    swa_indices: pl.Tensor[[T, SWA_WIN], pl.INT32],
    swa_lens: pl.Tensor[[T], pl.INT32],
    hca_cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    hca_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    csa_cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    csa_idx_slot_mapping: pl.Tensor[[T], pl.INT64],
    csa_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    csa_inner_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    hca_cmp_wkv: pl.Tensor[[HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_wgate: pl.Tensor[[HCA_MAIN_OUT_DIM, D], pl.BF16],
    hca_cmp_ape: pl.Tensor[[HCA_COMPRESS_RATIO, HCA_MAIN_OUT_DIM], pl.FP32],
    hca_cmp_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    hca_compress_state: pl.Tensor[
        [HCA_COMPRESS_STATE_BLOCK_NUM, HCA_COMPRESS_STATE_BLOCK_SIZE, HCA_COMPRESS_STATE_DIM],
        pl.FP32,
    ],
    hca_compress_state_block_table: pl.Tensor[[B, HCA_STATE_TABLE_BLOCKS_DYN], pl.INT32],
    csa_cmp_wkv: pl.Tensor[[CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_wgate: pl.Tensor[[CSA_MAIN_OUT_DIM, D], pl.BF16],
    csa_cmp_ape: pl.Tensor[[CSA_COMPRESS_RATIO, CSA_MAIN_OUT_DIM], pl.FP32],
    csa_cmp_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    csa_compress_state: pl.Tensor[[CSA_MAIN_STATE_BLOCK_NUM, CSA_MAIN_STATE_BLOCK_SIZE, CSA_MAIN_STATE_DIM], pl.FP32],
    csa_compress_state_block_table: pl.Tensor[[B, CSA_MAIN_STATE_TABLE_BLOCKS_DYN], pl.INT32],
    csa_idx_wq_b: pl.Tensor[[Q_LORA, CSA_IDX_N_HEADS * CSA_IDX_HEAD_DIM], pl.INT8, pl.NZ],
    csa_idx_wq_b_scale: pl.Tensor[[CSA_IDX_N_HEADS * CSA_IDX_HEAD_DIM], pl.FP32],
    csa_weights_proj: pl.Tensor[[D, CSA_IDX_N_HEADS], pl.BF16, pl.NZ],
    csa_hadamard_idx: pl.Tensor[[CSA_IDX_HEAD_DIM, CSA_IDX_HEAD_DIM], pl.BF16],
    csa_inner_wkv: pl.Tensor[[CSA_INNER_OUT_DIM, D], pl.BF16],
    csa_inner_wgate: pl.Tensor[[CSA_INNER_OUT_DIM, D], pl.BF16],
    csa_inner_ape: pl.Tensor[[CSA_COMPRESS_RATIO, CSA_INNER_OUT_DIM], pl.FP32],
    csa_inner_norm_w: pl.Tensor[[CSA_IDX_HEAD_DIM], pl.BF16],
    csa_inner_compress_state: pl.Tensor[
        [CSA_INNER_STATE_BLOCK_NUM, CSA_INNER_STATE_BLOCK_SIZE, CSA_INNER_STATE_DIM],
        pl.FP32,
    ],
    csa_inner_compress_state_block_table: pl.Tensor[[B, CSA_INNER_STATE_TABLE_BLOCKS_DYN], pl.INT32],
    hca_cmp_kv: pl.Tensor[
        [HCA_CMP_BLOCK_NUM, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16
    ],
    csa_cmp_kv: pl.Tensor[
        [CSA_CMP_BLOCK_NUM, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16
    ],
    hca_cmp_block_table: pl.Tensor[[B, HCA_CMP_TABLE_BLOCKS_DYN], pl.INT32],
    csa_cmp_block_table: pl.Tensor[[B, CSA_CMP_TABLE_BLOCKS_DYN], pl.INT32],
    idx_kv_cache: pl.Tensor[
        [CSA_IDX_CACHE_BLOCK_NUM, CSA_CMP_STORAGE_BLOCK_SIZE, 1, CSA_IDX_HEAD_DIM],
        pl.INT8,
    ],
    idx_kv_scale: pl.Tensor[
        [CSA_IDX_CACHE_BLOCK_NUM, CSA_CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32
    ],
    idx_block_table: pl.Tensor[[B, CSA_IDX_TABLE_BLOCKS_DYN], pl.INT32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids: pl.Tensor[[T], pl.INT64],
    routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
    shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[D], pl.FP32],
    recv_meta: pld.DistributedTensor[[N_RANKS, N_LOCAL], pl.INT32],
    recv_x: pld.DistributedTensor[[N_LOCAL * RECV_MAX, D], pl.INT8],
    recv_aux: pld.DistributedTensor[[N_LOCAL * RECV_MAX, AUX_PAD], pl.FP32],
    arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    routed_y_buf: pld.DistributedTensor[[N_ROUTES, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    x_next: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    layer_id: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
) -> None:
    hca_compress_state_block_table.bind_dynamic(1, HCA_STATE_TABLE_BLOCKS_DYN)
    csa_compress_state_block_table.bind_dynamic(1, CSA_MAIN_STATE_TABLE_BLOCKS_DYN)
    csa_inner_compress_state_block_table.bind_dynamic(1, CSA_INNER_STATE_TABLE_BLOCKS_DYN)
    hca_cmp_block_table.bind_dynamic(1, HCA_CMP_TABLE_BLOCKS_DYN)
    csa_cmp_block_table.bind_dynamic(1, CSA_CMP_TABLE_BLOCKS_DYN)
    idx_block_table.bind_dynamic(1, CSA_IDX_TABLE_BLOCKS_DYN)
    x_attn = pl.create_tensor([T, HC_MULT, D], dtype=pl.FP32)
    if layer_id < 2:
        attention_swa(
            x_hc,
            hc_attn_fn, hc_attn_scale, hc_attn_base,
            attn_norm_w, wq_a, wq_b, wq_b_scale,
            wkv, gamma_cq, gamma_ckv, freqs_cos, freqs_sin,
            swa_slot_mapping, swa_indices, swa_lens, position_ids,
            attn_sink, wo_a, wo_b, wo_b_scale,
            kv_cache,
            x_attn,
        )
    elif layer_id % 2 == 1:
        attention_hca(
            x_hc,
            hc_attn_fn, hc_attn_scale, hc_attn_base,
            attn_norm_w, wq_a, wq_b, wq_b_scale,
            wkv, gamma_cq, gamma_ckv, freqs_cos, freqs_sin, cmp_freqs_cos, cmp_freqs_sin,
            hca_cmp_wkv, hca_cmp_wgate, hca_cmp_ape, hca_cmp_norm_w,
            hca_compress_state, hca_compress_state_block_table,
            hca_cmp_kv, hca_cmp_block_table,
            ori_slot_mapping, window_swa_indices, window_swa_lens,
            hca_cmp_slot_mapping, hca_state_slot_mapping,
            position_ids, kv_seq_lens,
            attn_sink, wo_a, wo_b, wo_b_scale,
            kv_cache,
            x_attn,
        )
    else:
        attention_csa(
            x_hc,
            hc_attn_fn, hc_attn_scale, hc_attn_base,
            attn_norm_w, wq_a, wq_b, wq_b_scale,
            wkv, gamma_cq, gamma_ckv, freqs_cos, freqs_sin, cmp_freqs_cos, cmp_freqs_sin,
            csa_cmp_wkv, csa_cmp_wgate, csa_cmp_ape, csa_cmp_norm_w,
            csa_compress_state, csa_compress_state_block_table,
            csa_idx_wq_b, csa_idx_wq_b_scale, csa_weights_proj, csa_hadamard_idx,
            csa_inner_wkv, csa_inner_wgate, csa_inner_ape, csa_inner_norm_w,
            csa_inner_compress_state, csa_inner_compress_state_block_table,
            csa_cmp_kv, csa_cmp_block_table,
            idx_kv_cache, idx_kv_scale, idx_block_table,
            ori_slot_mapping, window_swa_indices, window_swa_lens,
            csa_cmp_slot_mapping, csa_idx_slot_mapping,
            csa_state_slot_mapping, csa_inner_state_slot_mapping,
            position_ids, kv_seq_lens,
            attn_sink, wo_a, wo_b, wo_b_scale,
            kv_cache,
            x_attn,
        )

    moe(
        x_attn,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        norm_w, gate_w, gate_bias, tid2eid, input_ids,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
        routed_w2, routed_w2_scale,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
        shared_w2, shared_w2_scale,
        x_next,
        recv_meta, recv_x, recv_aux, arrived, data_arrived,
        routed_y_buf, combine_arrived,
        layer_id, pl.const(T, pl.INT32), my_rank, pl.const(1, pl.INT32),
    )
    clear_moe_signals(x_next, arrived, data_arrived, combine_arrived)



@pl.jit.host
def l3_decode_layer(
    x_hc: pl.Tensor[[N_RANKS, T, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Array[N_RANKS, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[N_RANKS, pl.Tensor[[3], pl.FP32]],
    hc_attn_base: pl.Array[N_RANKS, pl.Tensor[[MIX_HC], pl.FP32]],
    attn_norm_w: pl.Array[N_RANKS, pl.Tensor[[D], pl.BF16]],
    wq_a: pl.Array[N_RANKS, pl.Tensor[[D, Q_LORA], pl.BF16]],
    wq_b: pl.Array[N_RANKS, pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8]],
    wq_b_scale: pl.Array[N_RANKS, pl.Tensor[[H * HEAD_DIM], pl.FP32]],
    wkv: pl.Array[N_RANKS, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    gamma_cq: pl.Array[N_RANKS, pl.Tensor[[Q_LORA], pl.BF16]],
    gamma_ckv: pl.Array[N_RANKS, pl.Tensor[[HEAD_DIM], pl.BF16]],
    freqs_cos: pl.Tensor[[N_RANKS, T, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[N_RANKS, T, ROPE_HEAD_DIM], pl.BF16],
    cmp_freqs_cos: pl.Tensor[[N_RANKS, B, HALF_ROPE], pl.FP32],
    cmp_freqs_sin: pl.Tensor[[N_RANKS, B, HALF_ROPE], pl.FP32],
    block_table: pl.Tensor[[N_RANKS, B, ORI_TABLE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[N_RANKS, T], pl.INT64],
    window_swa_indices: pl.Tensor[[N_RANKS, T, SWA_WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[N_RANKS, T], pl.INT32],
    swa_slot_mapping: pl.Tensor[[N_RANKS, T], pl.INT64],
    swa_indices: pl.Tensor[[N_RANKS, T, SWA_WIN], pl.INT32],
    swa_lens: pl.Tensor[[N_RANKS, T], pl.INT32],
    hca_cmp_slot_mapping: pl.Tensor[[N_RANKS, T], pl.INT64],
    hca_state_slot_mapping: pl.Tensor[[N_RANKS, T], pl.INT64],
    csa_cmp_slot_mapping: pl.Tensor[[N_RANKS, T], pl.INT64],
    csa_idx_slot_mapping: pl.Tensor[[N_RANKS, T], pl.INT64],
    csa_state_slot_mapping: pl.Tensor[[N_RANKS, T], pl.INT64],
    csa_inner_state_slot_mapping: pl.Tensor[[N_RANKS, T], pl.INT64],
    position_ids: pl.Tensor[[N_RANKS, T], pl.INT32],
    kv_seq_lens: pl.Tensor[[N_RANKS, B], pl.INT32],
    attn_sink: pl.Array[N_RANKS, pl.Tensor[[H], pl.FP32]],
    wo_a: pl.Array[N_RANKS, pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16]],
    wo_b: pl.Array[N_RANKS, pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8]],
    wo_b_scale: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
    hca_cmp_wkv: pl.Array[N_RANKS, pl.Tensor[[HCA_MAIN_OUT_DIM, D], pl.BF16]],
    hca_cmp_wgate: pl.Array[N_RANKS, pl.Tensor[[HCA_MAIN_OUT_DIM, D], pl.BF16]],
    hca_cmp_ape: pl.Array[N_RANKS, pl.Tensor[[HCA_COMPRESS_RATIO, HCA_MAIN_OUT_DIM], pl.FP32]],
    hca_cmp_norm_w: pl.Array[N_RANKS, pl.Tensor[[HEAD_DIM], pl.BF16]],
    hca_compress_state: pl.Array[
        N_RANKS, pl.Tensor[[HCA_COMPRESS_STATE_BLOCK_NUM, HCA_COMPRESS_STATE_BLOCK_SIZE, HCA_COMPRESS_STATE_DIM], pl.FP32],
    ],
    hca_compress_state_block_table: pl.Tensor[[N_RANKS, B, HCA_STATE_TABLE_BLOCKS_DYN], pl.INT32],
    csa_cmp_wkv: pl.Array[N_RANKS, pl.Tensor[[CSA_MAIN_OUT_DIM, D], pl.BF16]],
    csa_cmp_wgate: pl.Array[N_RANKS, pl.Tensor[[CSA_MAIN_OUT_DIM, D], pl.BF16]],
    csa_cmp_ape: pl.Array[N_RANKS, pl.Tensor[[CSA_COMPRESS_RATIO, CSA_MAIN_OUT_DIM], pl.FP32]],
    csa_cmp_norm_w: pl.Array[N_RANKS, pl.Tensor[[HEAD_DIM], pl.BF16]],
    csa_compress_state: pl.Array[
        N_RANKS, pl.Tensor[[CSA_MAIN_STATE_BLOCK_NUM, CSA_MAIN_STATE_BLOCK_SIZE, CSA_MAIN_STATE_DIM], pl.FP32],
    ],
    csa_compress_state_block_table: pl.Tensor[[N_RANKS, B, CSA_MAIN_STATE_TABLE_BLOCKS_DYN], pl.INT32],
    csa_idx_wq_b: pl.Array[N_RANKS, pl.Tensor[[Q_LORA, CSA_IDX_N_HEADS * CSA_IDX_HEAD_DIM], pl.INT8]],
    csa_idx_wq_b_scale: pl.Array[N_RANKS, pl.Tensor[[CSA_IDX_N_HEADS * CSA_IDX_HEAD_DIM], pl.FP32]],
    csa_weights_proj: pl.Array[N_RANKS, pl.Tensor[[D, CSA_IDX_N_HEADS], pl.BF16]],
    csa_hadamard_idx: pl.Array[N_RANKS, pl.Tensor[[CSA_IDX_HEAD_DIM, CSA_IDX_HEAD_DIM], pl.BF16]],
    csa_inner_wkv: pl.Array[N_RANKS, pl.Tensor[[CSA_INNER_OUT_DIM, D], pl.BF16]],
    csa_inner_wgate: pl.Array[N_RANKS, pl.Tensor[[CSA_INNER_OUT_DIM, D], pl.BF16]],
    csa_inner_ape: pl.Array[N_RANKS, pl.Tensor[[CSA_COMPRESS_RATIO, CSA_INNER_OUT_DIM], pl.FP32]],
    csa_inner_norm_w: pl.Array[N_RANKS, pl.Tensor[[CSA_IDX_HEAD_DIM], pl.BF16]],
    csa_inner_compress_state: pl.Array[
        N_RANKS, pl.Tensor[[CSA_INNER_STATE_BLOCK_NUM, CSA_INNER_STATE_BLOCK_SIZE, CSA_INNER_STATE_DIM], pl.FP32],
    ],
    csa_inner_compress_state_block_table: pl.Tensor[[N_RANKS, B, CSA_INNER_STATE_TABLE_BLOCKS_DYN], pl.INT32],
    hca_cmp_kv: pl.Array[
        N_RANKS, pl.Tensor[[HCA_CMP_BLOCK_NUM, HCA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    ],
    csa_cmp_kv: pl.Array[
        N_RANKS, pl.Tensor[[CSA_CMP_BLOCK_NUM, CSA_CMP_STORAGE_BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    ],
    hca_cmp_block_table: pl.Tensor[[N_RANKS, B, HCA_CMP_TABLE_BLOCKS_DYN], pl.INT32],
    csa_cmp_block_table: pl.Tensor[[N_RANKS, B, CSA_CMP_TABLE_BLOCKS_DYN], pl.INT32],
    idx_kv_cache: pl.Array[
        N_RANKS, pl.Tensor[[CSA_IDX_CACHE_BLOCK_NUM, CSA_CMP_STORAGE_BLOCK_SIZE, 1, CSA_IDX_HEAD_DIM], pl.INT8],
    ],
    idx_kv_scale: pl.Array[
        N_RANKS, pl.Tensor[[CSA_IDX_CACHE_BLOCK_NUM, CSA_CMP_STORAGE_BLOCK_SIZE, 1, 1], pl.FP32],
    ],
    idx_block_table: pl.Tensor[[N_RANKS, B, CSA_IDX_TABLE_BLOCKS_DYN], pl.INT32],
    hc_ffn_fn: pl.Array[N_RANKS, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[N_RANKS, pl.Tensor[[3], pl.FP32]],
    hc_ffn_base: pl.Array[N_RANKS, pl.Tensor[[MIX_HC], pl.FP32]],
    norm_w: pl.Array[N_RANKS, pl.Tensor[[D], pl.BF16]],
    gate_w: pl.Array[N_RANKS, pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32]],
    gate_bias: pl.Array[N_RANKS, pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32]],
    tid2eid: pl.Array[N_RANKS, pl.Tensor[[VOCAB, TOPK], pl.INT32]],
    input_ids: pl.Tensor[[N_RANKS, T], pl.INT64],
    routed_w1: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8]],
    routed_w1_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32]],
    routed_w3: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8]],
    routed_w3_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32]],
    routed_w2: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8]],
    routed_w2_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, D], pl.FP32]],
    shared_w1: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER, D], pl.INT8]],
    shared_w1_scale: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER], pl.FP32]],
    shared_w3: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER, D], pl.INT8]],
    shared_w3_scale: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER], pl.FP32]],
    shared_w2: pl.Array[N_RANKS, pl.Tensor[[D, MOE_INTER], pl.INT8]],
    shared_w2_scale: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
    kv_cache: pl.InOut[pl.Array[N_RANKS, pl.Tensor[[ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]]],
    x_next: pl.Out[pl.Tensor[[N_RANKS, T, HC_MULT, D], pl.FP32]],
    layer_id: pl.Scalar[pl.INT32],
):
    hca_compress_state_block_table.bind_dynamic(2, HCA_STATE_TABLE_BLOCKS_DYN)
    csa_compress_state_block_table.bind_dynamic(2, CSA_MAIN_STATE_TABLE_BLOCKS_DYN)
    csa_inner_compress_state_block_table.bind_dynamic(2, CSA_INNER_STATE_TABLE_BLOCKS_DYN)
    hca_cmp_block_table.bind_dynamic(2, HCA_CMP_TABLE_BLOCKS_DYN)
    csa_cmp_block_table.bind_dynamic(2, CSA_CMP_TABLE_BLOCKS_DYN)
    idx_block_table.bind_dynamic(2, CSA_IDX_TABLE_BLOCKS_DYN)
    recv_meta_buf = pld.alloc_window_buffer([N_RANKS, N_LOCAL], dtype=pl.INT32)
    recv_x_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, D], dtype=pl.INT8)
    recv_aux_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, AUX_PAD], dtype=pl.FP32)
    arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    data_arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    routed_y_buf_buf = pld.alloc_window_buffer([N_ROUTES, D], dtype=pl.BF16)
    combine_arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)

    for r in pl.range(pld.world_size()):
        recv_meta = pld.window(recv_meta_buf, [N_RANKS, N_LOCAL], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buf, [N_LOCAL * RECV_MAX, D], dtype=pl.INT8)
        recv_aux = pld.window(recv_aux_buf, [N_LOCAL * RECV_MAX, AUX_PAD], dtype=pl.FP32)
        arrived = pld.window(arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
        data_arrived = pld.window(data_arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
        routed_y_buf = pld.window(routed_y_buf_buf, [N_ROUTES, D], dtype=pl.BF16)
        combine_arrived = pld.window(combine_arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
        decode_layer(
            x_hc[r],
            hc_attn_fn[r], hc_attn_scale[r], hc_attn_base[r],
            attn_norm_w[r], wq_a[r], wq_b[r], wq_b_scale[r],
            wkv[r], gamma_cq[r], gamma_ckv[r], freqs_cos[r], freqs_sin[r],
            cmp_freqs_cos[r], cmp_freqs_sin[r],
            block_table[r],
            ori_slot_mapping[r],
            window_swa_indices[r], window_swa_lens[r],
            swa_slot_mapping[r],
            swa_indices[r], swa_lens[r],
            hca_cmp_slot_mapping[r], hca_state_slot_mapping[r],
            csa_cmp_slot_mapping[r], csa_idx_slot_mapping[r],
            csa_state_slot_mapping[r], csa_inner_state_slot_mapping[r],
            position_ids[r], kv_seq_lens[r],
            attn_sink[r], wo_a[r], wo_b[r], wo_b_scale[r],
            hca_cmp_wkv[r], hca_cmp_wgate[r], hca_cmp_ape[r], hca_cmp_norm_w[r],
            hca_compress_state[r], hca_compress_state_block_table[r],
            csa_cmp_wkv[r], csa_cmp_wgate[r], csa_cmp_ape[r], csa_cmp_norm_w[r],
            csa_compress_state[r], csa_compress_state_block_table[r],
            csa_idx_wq_b[r], csa_idx_wq_b_scale[r], csa_weights_proj[r], csa_hadamard_idx[r],
            csa_inner_wkv[r], csa_inner_wgate[r], csa_inner_ape[r], csa_inner_norm_w[r],
            csa_inner_compress_state[r], csa_inner_compress_state_block_table[r],
            hca_cmp_kv[r], csa_cmp_kv[r],
            hca_cmp_block_table[r], csa_cmp_block_table[r],
            idx_kv_cache[r], idx_kv_scale[r], idx_block_table[r],
            hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
            norm_w[r], gate_w[r], gate_bias[r], tid2eid[r], input_ids[r],
            routed_w1[r], routed_w1_scale[r], routed_w3[r], routed_w3_scale[r],
            routed_w2[r], routed_w2_scale[r],
            shared_w1[r], shared_w1_scale[r], shared_w3[r], shared_w3_scale[r],
            shared_w2[r], shared_w2_scale[r],
            recv_meta, recv_x, recv_aux, arrived, data_arrived,
            routed_y_buf, combine_arrived,
            kv_cache[r],
            x_next[r],
            layer_id, r,
            device=r,
        )


def golden_decode_layer(tensors):
    import torch

    x_attn = torch.empty_like(tensors["x_hc"])
    for r in range(N_RANKS):
        golden_attention_swa({
            "x_hc": tensors["x_hc"][r],
            "hc_attn_fn": tensors["hc_attn_fn"][r],
            "hc_attn_scale": tensors["hc_attn_scale"][r],
            "hc_attn_base": tensors["hc_attn_base"][r],
            "attn_norm_w": tensors["attn_norm_w"][r],
            "wq_a": tensors["wq_a"][r],
            "wq_b": tensors["wq_b"][r],
            "wq_b_scale": tensors["wq_b_scale"][r],
            "wkv": tensors["wkv"][r],
            "gamma_cq": tensors["gamma_cq"][r],
            "gamma_ckv": tensors["gamma_ckv"][r],
            "freqs_cos": tensors["freqs_cos"][r],
            "freqs_sin": tensors["freqs_sin"][r],
            "kv_cache": tensors["kv_cache"][r],
            "block_table": tensors["block_table"][r],
            "ori_slot_mapping": tensors["ori_slot_mapping"][r],
            "window_swa_indices": tensors["window_swa_indices"][r],
            "window_swa_lens": tensors["window_swa_lens"][r],
            "swa_slot_mapping": tensors["swa_slot_mapping"][r],
            "swa_indices": tensors["swa_indices"][r],
            "swa_lens": tensors["swa_lens"][r],
            "position_ids": tensors["position_ids"][r],
            "attn_sink": tensors["attn_sink"][r],
            "wo_a": tensors["wo_a"][r],
            "wo_b": tensors["wo_b"][r],
            "wo_b_scale": tensors["wo_b_scale"][r],
            "x_out": x_attn[r],
        })

    moe_tensors = dict(tensors)
    moe_tensors["x_hc"] = x_attn
    moe_tensors["num_tokens"] = T
    golden_moe(moe_tensors)


def golden_decode_layer_hca(tensors):
    import torch

    x_attn = torch.empty_like(tensors["x_hc"])
    for r in range(N_RANKS):
        golden_attention_hca({
            "x_hc": tensors["x_hc"][r],
            "hc_attn_fn": tensors["hc_attn_fn"][r],
            "hc_attn_scale": tensors["hc_attn_scale"][r],
            "hc_attn_base": tensors["hc_attn_base"][r],
            "attn_norm_w": tensors["attn_norm_w"][r],
            "wq_a": tensors["wq_a"][r],
            "wq_b": tensors["wq_b"][r],
            "wq_b_scale": tensors["wq_b_scale"][r],
            "wkv": tensors["wkv"][r],
            "gamma_cq": tensors["gamma_cq"][r],
            "gamma_ckv": tensors["gamma_ckv"][r],
            "freqs_cos": tensors["freqs_cos"][r],
            "freqs_sin": tensors["freqs_sin"][r],
            "cmp_freqs_cos": tensors["cmp_freqs_cos"][r],
            "cmp_freqs_sin": tensors["cmp_freqs_sin"][r],
            "cmp_wkv": tensors["cmp_wkv"][r],
            "cmp_wgate": tensors["cmp_wgate"][r],
            "cmp_ape": tensors["cmp_ape"][r],
            "cmp_norm_w": tensors["cmp_norm_w"][r],
            "compress_state": tensors["compress_state"][r],
            "compress_state_block_table": tensors["compress_state_block_table"][r],
            "kv_cache": tensors["kv_cache"][r],
            "cmp_kv": tensors["cmp_kv"][r],
            "cmp_block_table": tensors["hca_cmp_block_table"][r],
            "ori_slot_mapping": tensors["ori_slot_mapping"][r],
            "window_swa_indices": tensors["window_swa_indices"][r],
            "window_swa_lens": tensors["window_swa_lens"][r],
            "cmp_slot_mapping": tensors["cmp_slot_mapping"][r],
            "state_slot_mapping": tensors["state_slot_mapping"][r],
            "position_ids": tensors["position_ids"][r],
            "kv_seq_lens": tensors["kv_seq_lens"][r],
            "attn_sink": tensors["attn_sink"][r],
            "wo_a": tensors["wo_a"][r],
            "wo_b": tensors["wo_b"][r],
            "wo_b_scale": tensors["wo_b_scale"][r],
            "x_out": x_attn[r],
        })

    moe_tensors = dict(tensors)
    moe_tensors["x_hc"] = x_attn
    moe_tensors["num_tokens"] = T
    golden_moe(moe_tensors)


def golden_decode_layer_csa(tensors):
    import torch

    x_attn = torch.empty_like(tensors["x_hc"])
    for r in range(N_RANKS):
        golden_attention_csa({
            "x_hc": tensors["x_hc"][r],
            "hc_attn_fn": tensors["hc_attn_fn"][r],
            "hc_attn_scale": tensors["hc_attn_scale"][r],
            "hc_attn_base": tensors["hc_attn_base"][r],
            "attn_norm_w": tensors["attn_norm_w"][r],
            "wq_a": tensors["wq_a"][r],
            "wq_b": tensors["wq_b"][r],
            "wq_b_scale": tensors["wq_b_scale"][r],
            "wkv": tensors["wkv"][r],
            "gamma_cq": tensors["gamma_cq"][r],
            "gamma_ckv": tensors["gamma_ckv"][r],
            "freqs_cos": tensors["freqs_cos"][r],
            "freqs_sin": tensors["freqs_sin"][r],
            "cmp_freqs_cos": tensors["cmp_freqs_cos"][r],
            "cmp_freqs_sin": tensors["cmp_freqs_sin"][r],
            "cmp_wkv": tensors["cmp_wkv"][r],
            "cmp_wgate": tensors["cmp_wgate"][r],
            "cmp_ape": tensors["cmp_ape"][r],
            "cmp_norm_w": tensors["cmp_norm_w"][r],
            "compress_state": tensors["compress_state"][r],
            "compress_state_block_table": tensors["compress_state_block_table"][r],
            "idx_wq_b": tensors["idx_wq_b"][r],
            "idx_wq_b_scale": tensors["idx_wq_b_scale"][r],
            "weights_proj": tensors["weights_proj"][r],
            "hadamard_idx": tensors["hadamard_idx"][r],
            "inner_wkv": tensors["inner_wkv"][r],
            "inner_wgate": tensors["inner_wgate"][r],
            "inner_ape": tensors["inner_ape"][r],
            "inner_norm_w": tensors["inner_norm_w"][r],
            "inner_compress_state": tensors["inner_compress_state"][r],
            "inner_compress_state_block_table": tensors["inner_compress_state_block_table"][r],
            "kv_cache": tensors["kv_cache"][r],
            "cmp_kv": tensors["cmp_kv"][r],
            "cmp_block_table": tensors["csa_cmp_block_table"][r],
            "idx_kv_cache": tensors["idx_kv_cache"][r],
            "idx_kv_scale": tensors["idx_kv_scale"][r],
            "idx_block_table": tensors["idx_block_table"][r],
            "ori_slot_mapping": tensors["ori_slot_mapping"][r],
            "window_swa_indices": tensors["window_swa_indices"][r],
            "window_swa_lens": tensors["window_swa_lens"][r],
            "cmp_slot_mapping": tensors["cmp_slot_mapping"][r],
            "idx_slot_mapping": tensors["idx_slot_mapping"][r],
            "state_slot_mapping": tensors["state_slot_mapping"][r],
            "inner_state_slot_mapping": tensors["inner_state_slot_mapping"][r],
            "position_ids": tensors["position_ids"][r],
            "kv_seq_lens": tensors["kv_seq_lens"][r],
            "attn_sink": tensors["attn_sink"][r],
            "wo_a": tensors["wo_a"][r],
            "wo_b": tensors["wo_b"][r],
            "wo_b_scale": tensors["wo_b_scale"][r],
            "x_out": x_attn[r],
        })

    moe_tensors = dict(tensors)
    moe_tensors["x_hc"] = x_attn
    moe_tensors["num_tokens"] = T
    golden_moe(moe_tensors)


def golden_decode_layer_auto(tensors):
    attention_mode = _attention_kind_for_layer(int(tensors["layer_id"]))
    if attention_mode == "swa":
        golden_decode_layer(tensors)
    elif attention_mode == "hca":
        mapped = dict(tensors)
        mapped.update({
            "cmp_wkv": tensors["hca_cmp_wkv"],
            "cmp_wgate": tensors["hca_cmp_wgate"],
            "cmp_ape": tensors["hca_cmp_ape"],
            "cmp_norm_w": tensors["hca_cmp_norm_w"],
            "compress_state": tensors["hca_compress_state"],
            "compress_state_block_table": tensors["hca_compress_state_block_table"],
            "cmp_kv": tensors["hca_cmp_kv"],
            "cmp_slot_mapping": tensors["hca_cmp_slot_mapping"],
            "state_slot_mapping": tensors["hca_state_slot_mapping"],
        })
        golden_decode_layer_hca(mapped)
    else:
        mapped = dict(tensors)
        mapped.update({
            "cmp_wkv": tensors["csa_cmp_wkv"],
            "cmp_wgate": tensors["csa_cmp_wgate"],
            "cmp_ape": tensors["csa_cmp_ape"],
            "cmp_norm_w": tensors["csa_cmp_norm_w"],
            "compress_state": tensors["csa_compress_state"],
            "compress_state_block_table": tensors["csa_compress_state_block_table"],
            "idx_wq_b": tensors["csa_idx_wq_b"],
            "idx_wq_b_scale": tensors["csa_idx_wq_b_scale"],
            "weights_proj": tensors["csa_weights_proj"],
            "hadamard_idx": tensors["csa_hadamard_idx"],
            "inner_wkv": tensors["csa_inner_wkv"],
            "inner_wgate": tensors["csa_inner_wgate"],
            "inner_ape": tensors["csa_inner_ape"],
            "inner_norm_w": tensors["csa_inner_norm_w"],
            "inner_compress_state": tensors["csa_inner_compress_state"],
            "inner_compress_state_block_table": tensors["csa_inner_compress_state_block_table"],
            "cmp_kv": tensors["csa_cmp_kv"],
            "cmp_slot_mapping": tensors["csa_cmp_slot_mapping"],
            "idx_slot_mapping": tensors["csa_idx_slot_mapping"],
            "state_slot_mapping": tensors["csa_state_slot_mapping"],
            "inner_state_slot_mapping": tensors["csa_inner_state_slot_mapping"],
        })
        golden_decode_layer_csa(mapped)


def _ranked_init(single_spec, *, replicated=False):
    import torch

    def init():
        if replicated:
            value = single_spec.create_tensor()
            return value.unsqueeze(0).expand(N_RANKS, *value.shape).contiguous()
        return torch.stack([single_spec.create_tensor() for _ in range(N_RANKS)], dim=0)

    return init


def _validate_layer_id(layer_id):
    if not 0 <= layer_id < MODEL_CONFIG.num_hidden_layers:
        raise ValueError(
            f"layer_id must be in [0, {MODEL_CONFIG.num_hidden_layers - 1}] "
            f"for {MODEL_CONFIG.name} hidden layers, got {layer_id}"
        )


def _attention_kind_for_layer(layer_id):
    _validate_layer_id(layer_id)
    ratio = MODEL_CONFIG.compress_ratios[layer_id]
    if ratio == 0:
        return "swa"
    if ratio == 128:
        return "hca"
    if ratio == 4:
        return "csa"
    raise ValueError(f"unsupported compress ratio {ratio} for layer_id={layer_id}")



def order_specs(entry, specs):
    """Order fixture specs to match the entry parameter order."""
    positions = {name: index for index, name in enumerate(entry.param_names)}
    return sorted(specs, key=lambda spec: positions[spec.name])


def build_tensor_specs(start_pos=DECODE_START_POS, layer_id=10):
    import torch
    from utils import block_table
    from golden import ScalarSpec, TensorSpec

    _validate_layer_id(layer_id)

    swa_specs = {
        spec.name: spec
        for spec in build_attention_tensor_specs(start_pos)
        if isinstance(spec, TensorSpec)
    }
    hca_specs = {
        spec.name: spec
        for spec in build_hca_tensor_specs(start_pos)
        if isinstance(spec, TensorSpec)
    }
    csa_specs = {
        spec.name: spec
        for spec in build_csa_tensor_specs(start_pos)
        if isinstance(spec, TensorSpec)
    }
    moe_specs = build_moe_tensor_specs(layer_id)
    moe_tensor_specs = {spec.name: spec for spec in moe_specs if isinstance(spec, TensorSpec)}
    attention_kind = _attention_kind_for_layer(layer_id)
    active_specs = {
        "swa": swa_specs,
        "hca": hca_specs,
        "csa": csa_specs,
    }[attention_kind]

    def init_block_table():
        return block_table(batch=B, table_blocks=ORI_TABLE_MAX_BLOCKS, physical_blocks=ORI_BLOCK_NUM)

    replicated_attention = {
        "hc_attn_fn",
        "hc_attn_scale",
        "hc_attn_base",
        "attn_norm_w",
        "wq_a",
        "wq_b",
        "wq_b_scale",
        "wkv",
        "gamma_cq",
        "gamma_ckv",
        "attn_sink",
        "wo_a",
        "wo_b",
        "wo_b_scale",
        "hca_cmp_wkv",
        "hca_cmp_wgate",
        "hca_cmp_ape",
        "hca_cmp_norm_w",
        "csa_cmp_wkv",
        "csa_cmp_wgate",
        "csa_cmp_ape",
        "csa_cmp_norm_w",
        "csa_idx_wq_b",
        "csa_idx_wq_b_scale",
        "csa_weights_proj",
        "csa_hadamard_idx",
        "csa_inner_wkv",
        "csa_inner_wgate",
        "csa_inner_ape",
        "csa_inner_norm_w",
    }
    attention_specs = [
        ("x_hc", swa_specs["x_hc"]),
        ("hc_attn_fn", swa_specs["hc_attn_fn"]),
        ("hc_attn_scale", swa_specs["hc_attn_scale"]),
        ("hc_attn_base", swa_specs["hc_attn_base"]),
        ("attn_norm_w", swa_specs["attn_norm_w"]),
        ("wq_a", swa_specs["wq_a"]),
        ("wq_b", swa_specs["wq_b"]),
        ("wq_b_scale", swa_specs["wq_b_scale"]),
        ("wkv", swa_specs["wkv"]),
        ("gamma_cq", swa_specs["gamma_cq"]),
        ("gamma_ckv", swa_specs["gamma_ckv"]),
        ("freqs_cos", active_specs["freqs_cos"]),
        ("freqs_sin", active_specs["freqs_sin"]),
        ("cmp_freqs_cos", active_specs.get("cmp_freqs_cos", hca_specs["cmp_freqs_cos"])),
        ("cmp_freqs_sin", active_specs.get("cmp_freqs_sin", hca_specs["cmp_freqs_sin"])),
        ("kv_cache", swa_specs["kv_cache"]),
        ("block_table", TensorSpec("block_table", [B, ORI_TABLE_MAX_BLOCKS], torch.int32, init_value=init_block_table)),
        ("ori_slot_mapping", active_specs.get("ori_slot_mapping", hca_specs["ori_slot_mapping"])),
        ("window_swa_indices", hca_specs["window_swa_indices"]),
        ("window_swa_lens", hca_specs["window_swa_lens"]),
        ("swa_slot_mapping", swa_specs["swa_slot_mapping"]),
        ("swa_indices", swa_specs["swa_indices"]),
        ("swa_lens", swa_specs["swa_lens"]),
        ("hca_cmp_slot_mapping", hca_specs["cmp_slot_mapping"]),
        ("hca_state_slot_mapping", hca_specs["state_slot_mapping"]),
        ("csa_cmp_slot_mapping", csa_specs["cmp_slot_mapping"]),
        ("csa_idx_slot_mapping", csa_specs["idx_slot_mapping"]),
        ("csa_state_slot_mapping", csa_specs["state_slot_mapping"]),
        ("csa_inner_state_slot_mapping", csa_specs["inner_state_slot_mapping"]),
        ("position_ids", active_specs["position_ids"]),
        ("kv_seq_lens", active_specs.get("kv_seq_lens", hca_specs["kv_seq_lens"])),
        ("attn_sink", swa_specs["attn_sink"]),
        ("wo_a", swa_specs["wo_a"]),
        ("wo_b", swa_specs["wo_b"]),
        ("wo_b_scale", swa_specs["wo_b_scale"]),
        ("hca_cmp_wkv", hca_specs["cmp_wkv"]),
        ("hca_cmp_wgate", hca_specs["cmp_wgate"]),
        ("hca_cmp_ape", hca_specs["cmp_ape"]),
        ("hca_cmp_norm_w", hca_specs["cmp_norm_w"]),
        ("hca_compress_state", hca_specs["compress_state"]),
        ("hca_compress_state_block_table", hca_specs["compress_state_block_table"]),
        ("csa_cmp_wkv", csa_specs["cmp_wkv"]),
        ("csa_cmp_wgate", csa_specs["cmp_wgate"]),
        ("csa_cmp_ape", csa_specs["cmp_ape"]),
        ("csa_cmp_norm_w", csa_specs["cmp_norm_w"]),
        ("csa_compress_state", csa_specs["compress_state"]),
        ("csa_compress_state_block_table", csa_specs["compress_state_block_table"]),
        ("csa_idx_wq_b", csa_specs["idx_wq_b"]),
        ("csa_idx_wq_b_scale", csa_specs["idx_wq_b_scale"]),
        ("csa_weights_proj", csa_specs["weights_proj"]),
        ("csa_hadamard_idx", csa_specs["hadamard_idx"]),
        ("csa_inner_wkv", csa_specs["inner_wkv"]),
        ("csa_inner_wgate", csa_specs["inner_wgate"]),
        ("csa_inner_ape", csa_specs["inner_ape"]),
        ("csa_inner_norm_w", csa_specs["inner_norm_w"]),
        ("csa_inner_compress_state", csa_specs["inner_compress_state"]),
        ("csa_inner_compress_state_block_table", csa_specs["inner_compress_state_block_table"]),
        ("hca_cmp_kv", hca_specs["cmp_kv"]),
        ("csa_cmp_kv", csa_specs["cmp_kv"]),
        ("hca_cmp_block_table", hca_specs["cmp_block_table"]),
        ("csa_cmp_block_table", csa_specs["cmp_block_table"]),
        ("idx_kv_cache", csa_specs["idx_kv_cache"]),
        ("idx_kv_scale", csa_specs["idx_kv_scale"]),
        ("idx_block_table", csa_specs["idx_block_table"]),
    ]

    specs = [
        TensorSpec(
            name,
            [N_RANKS, *spec.shape],
            spec.dtype,
            init_value=_ranked_init(spec, replicated=name in replicated_attention),
        )
        for name, spec in attention_specs
    ]

    for spec in moe_specs:
        if not isinstance(spec, TensorSpec):
            continue
        if spec.name in {"x_hc", "x_next"}:
            continue
        if spec.name == "tid2eid":
            def init_tid2eid():
                base = torch.arange(VOCAB, dtype=torch.int32).reshape(VOCAB, 1) * TOPK
                offs = torch.arange(TOPK, dtype=torch.int32).reshape(1, TOPK)
                table = (base + offs) % N_EXPERTS_GLOBAL
                return table.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

            specs.append(TensorSpec("tid2eid", spec.shape, spec.dtype, init_value=init_tid2eid))
        elif spec.name == "input_ids":
            def init_input_ids():
                ids = torch.arange(T, dtype=torch.int64)
                return ids.unsqueeze(0).expand(N_RANKS, -1).contiguous()

            specs.append(TensorSpec("input_ids", spec.shape, spec.dtype, init_value=init_input_ids))
        else:
            specs.append(moe_tensor_specs[spec.name])

    # Keep the static weight parameters device-resident (child_memory), sharded
    # per rank: each shard is uploaded to its card once and reused across
    # dispatches, skipping the per-dispatch H2D/D2H. The attention weights are
    # exactly ``replicated_attention`` (every attention param that is not a
    # KV/state cache or per-step metadata); the MoE set adds the FFN/gate/expert
    # weights and the static tid2eid route table. The KV/state caches
    # (RESIDENT_CACHE_NAMES) are kept resident too — the written kv_cache is also
    # an InOut (line above) and read back once at the end for validation;
    # the others are read-only inputs. NOT resident: the per-step slot mappings /
    # block tables / ids / position_ids / kv_seq_lens, the input activation
    # (x_hc), and the output (x_next), which change per token.
    RESIDENT_WEIGHT_NAMES = replicated_attention | {
        "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "norm_w",
        "gate_w", "gate_bias", "tid2eid",
        "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale",
        "routed_w2", "routed_w2_scale",
        "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale",
        "shared_w2", "shared_w2_scale",
    }
    RESIDENT_CACHE_NAMES = {
        "kv_cache", "hca_cmp_kv", "csa_cmp_kv", "idx_kv_cache", "idx_kv_scale",
        "csa_compress_state", "csa_inner_compress_state", "hca_compress_state",
    }
    for spec in specs:
        if spec.name in RESIDENT_WEIGHT_NAMES or spec.name in RESIDENT_CACHE_NAMES:
            spec.resident = "stacked"

    specs.extend([
        TensorSpec("x_next", [N_RANKS, T, HC_MULT, D], torch.float32),
        ScalarSpec("layer_id", torch.int32, layer_id),
    ])
    return order_specs(l3_decode_layer, specs)


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, ratio_reldiff, run
    from utils import parse_start_pos_arg

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--ep", type=int, default=N_RANKS, choices=[2, 4, 8],
                        help="EP world size / rank count (parsed at import by decode_moe)")
    parser.add_argument("-d", "--device", type=str,
                        default=",".join(str(i) for i in range(N_RANKS)),
                        help=f"comma-separated device ids; need at least {N_RANKS}")
    parser.add_argument("--start-pos", type=str, default=str(DECODE_START_POS),
                        help="Fixture start_pos: one value or a comma-separated per-request list; default is the 8k target.")
    parser.add_argument("--layer-id", type=int, default=10)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    device_ids = [int(d) for d in args.device.split(",")]
    assert len(device_ids) >= N_RANKS, f"need at least {N_RANKS} devices, got {device_ids}"
    host_fn = l3_decode_layer
    golden_fn = golden_decode_layer_auto

    result = run(
        fn=host_fn,
        specs=build_tensor_specs(
            start_pos=parse_start_pos_arg(args.start_pos),
            layer_id=args.layer_id,
        ),
        golden_fn=golden_fn,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        config=dict(
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(
                device_ids=device_ids[:N_RANKS],
                num_sub_workers=0,
            ),
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            # Real-weight x_next over-thd fractions (frac>5e-3 / frac>1e-2):
            # swa(L0) 0.7% / 0.006%, hca(L9) 0.5% / 0.003%, csa(L8) 3.8% / 0.4%.
            "x_next": ratio_reldiff(diff_thd=0.01, pct_thd=0.05),
            "kv_cache": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
