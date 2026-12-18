# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4.1-Flash 40-layer decode backbone with retained HC state."""

import pypto.language as pl
import pypto.language.distributed as pld

from ..compressor import STATE_WIDTH
from ..config import (
    B_DYN,
    BLOCK_SIZE,
    C1A_STORAGE_ROWS,
    C2A_STORAGE_ROWS,
    COMPRESSED_CACHE_BYTES,
    COMPRESSED_POOL_UNIT_ROWS,
    DECODE_INPUT_MAX_TOKENS,
    DSPARK_LAST_TARGET_LAYER,
    DSPARK_TARGET_LAYER_IDS,
    INDEX_CACHE_GROUP,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    MOE_TOKENS,
    N_EXPERTS,
    Q_START_DYN,
    ROUTED_W2_PANEL_BYTES,
    ROUTED_W2_PANELS,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W13_PANELS,
    STATE_CAPACITY,
    T_DYN,
    T_PAD,
    TP_SIZE,
    W2_K,
    WEIGHT_BANK_SIZE,
    WINDOW_CACHE_BYTES,
    T,
)
from ..config import MOE_INTER_LOCAL as MOE_INTER
from ..engram import ENGRAM_K, ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL
from ..hc import HC_COL_TILE, HC_PARTIAL_STRIDE, clear_hc_padding
from ..input_pack import prepare_compressed_lens
from ..rope_tables import ROPE_ROWS_DYN, materialize_rope_rows
from ..target_layers import (
    C2A_SOURCE_COUNT,
    CANDIDATE_BLOCK_SIZE,
    CANDIDATE_TOPK_BLOCKS,
    COMPRESSED_SOURCE_UNITS,
    DSPARK_MAIN_IN,
    ENGRAM_LAYERS,
    FWD_C1A_TABLE_DYN,
    FWD_C2A_TABLE_DYN,
    FWD_CMP_BLOCKS_DYN,
    FWD_INDEX_BLOCKS_DYN,
    FWD_ORI_BLOCKS_DYN,
    FWD_STATE_BLOCKS_DYN,
    HC_DIM,
    HC_MULT,
    HEAD_DIM,
    INDEX_DIM,
    INDEX_H,
    INDEX_SOURCE_COUNT,
    INDEX_TOPK,
    KV_SOURCE_COUNT,
    MIX_HC,
    MX_GROUP,
    N_LAYERS,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    ROPE_DIM,
    TOPK,
    D,
    capture_dspark_target_hidden,
)
from .decode_attn_tp import (
    decode_c1a_full,
    decode_c1a_reindex,
    decode_c1a_reuse,
    decode_c2a_full,
    decode_c2a_reuse,
    decode_swa,
)
from .engram import engram
from .moe_tp import moe_tp


@pl.jit.inline(auto_scope=False)
def decode_encoder(
    attn_collapsed: pl.Tensor,
    attn_sq: pl.Tensor,
    eng_rows: pl.Tensor[[32, ENGRAM_K], pl.FP8E4M3FN],
    eng_codes: pl.Tensor[[32, ENGRAM_K // 32], pl.FP8E8M0],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    engram_kv_window: pl.InOut[pld.DistributedTensor[[ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], pl.BF16]],
    engram_signal: pl.InOut[pld.DistributedTensor[[TP_SIZE, 1], pl.INT32]],
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wkv: pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    token_rope_cos: pl.Out[pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32]],
    token_rope_sin: pl.Out[pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32]],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]
    ],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0
        ]
    ],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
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
    routed_w2: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8
    ],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    active_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
) -> tuple[
    pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32],
    pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32],
]:
    x_hc.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    c2a_compressed_slots.bind_dynamic(0, T_DYN)
    c2a_index_block_table.bind_dynamic(0, B_DYN)
    c2a_index_block_table.bind_dynamic(1, FWD_C2A_TABLE_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    tokens = pl.tensor.dim(x_hc, 0)
    position_ids.bind_dynamic(0, T_DYN)
    freqs_cos.bind_dynamic(1, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(1, ROPE_ROWS_DYN)
    compressed_token_rope_cos = pl.slice(token_rope_cos, [tokens, ROPE_DIM // 2], [0, 0])
    compressed_token_rope_sin = pl.slice(token_rope_sin, [tokens, ROPE_DIM // 2], [0, 0])
    base_rope_cos = pl.create_tensor([tokens, ROPE_DIM // 2], dtype=pl.FP32)
    base_rope_sin = pl.create_tensor([tokens, ROPE_DIM // 2], dtype=pl.FP32)
    c2a_rope_cos = pl.create_tensor([tokens, ROPE_DIM // 2], dtype=pl.FP32)
    c2a_rope_sin = pl.create_tensor([tokens, ROPE_DIM // 2], dtype=pl.FP32)
    materialize_rope_rows(
        freqs_cos[0],
        freqs_sin[0],
        position_ids,
        active_tokens,
        base_rope_cos,
        base_rope_sin,
        False,
        worker_limit=32,
    )
    materialize_rope_rows(
        freqs_cos[1],
        freqs_sin[1],
        position_ids,
        active_tokens,
        compressed_token_rope_cos,
        compressed_token_rope_sin,
        False,
        worker_limit=32,
    )
    materialize_rope_rows(
        freqs_cos[1],
        freqs_sin[1],
        position_ids,
        active_tokens,
        c2a_rope_cos,
        c2a_rope_sin,
        True,
        worker_limit=32,
    )
    c2a_compressed_lens = pl.create_tensor([tokens], dtype=pl.INT32)
    capacity = pl.tensor.dim(c2a_index_block_table, 1) * C2A_STORAGE_ROWS
    prepare_compressed_lens(position_ids, c2a_compressed_lens, 1, capacity)
    window_blocks_per_layer = pl.tensor.dim(window_cache_pool, 0) // N_LAYERS
    compressed_blocks_per_source = pl.tensor.dim(compressed_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    index_blocks_per_source = pl.tensor.dim(index_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    state_blocks_per_source = pl.tensor.dim(state_cache_pool, 0) // C2A_SOURCE_COUNT
    attention_hidden = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
    clear_hc_padding(attention_hidden, T)
    moe_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    moe_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    attention_pre_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    topk_indices = pl.create_tensor([tokens, INDEX_TOPK], dtype=pl.INT32)
    memory_rows = pl.create_tensor([32, 65536], dtype=pl.BF16)
    previous_engram_gate = pl.system.task_invalid()
    for layer in pl.range(0, 20):
        if layer == ENGRAM_LAYERS[0] or layer == ENGRAM_LAYERS[1]:
            with pl.scope():
                engram_slot = layer // 14
                layer_engram_scale = pl.slice(
                    engram_wkv_scale, [ENGRAM_K // 32, KV_OUT_LOCAL], [engram_slot * (ENGRAM_K // 32), 0]
                )
                previous_engram_gate = engram(
                    eng_rows,
                    eng_codes,
                    engram_slot,
                    engram_wkv[engram_slot],
                    layer_engram_scale,
                    engram_weight[engram_slot],
                    x_hc,
                    x_hc,
                    engram_kv_window,
                    engram_signal,
                    rank,
                    previous_engram_gate,
                )
        with pl.scope():
            weight_layer = layer % WEIGHT_BANK_SIZE
            layer_window_cache = pl.slice(
                window_cache_pool,
                [window_blocks_per_layer, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES],
                [layer * window_blocks_per_layer, 0, 0, 0],
            )
            layer_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(
                hc_attn_fn, [MIX_HC, HC_DIM], [weight_layer * MIX_HC, 0]
            )
            layer_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [weight_layer * 3])
            layer_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(
                hc_attn_base, [MIX_HC], [weight_layer * MIX_HC]
            )
            layer_norm_weight: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_weight, [D], [weight_layer * D])
            layer_wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN] = wq_a[weight_layer]
            layer_wq_a_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0] = pl.slice(
                wq_a_scale, [D // MX_GROUP, Q_LORA], [weight_layer * (D // MX_GROUP), 0]
            )
            layer_q_norm: pl.Tensor[[Q_LORA], pl.BF16] = pl.slice(
                q_norm_weight, [Q_LORA], [weight_layer * Q_LORA]
            )
            layer_wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN] = wq_b[weight_layer]
            layer_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0] = pl.slice(
                wq_b_scale, [Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], [weight_layer * (Q_LORA // MX_GROUP), 0]
            )
            layer_wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN] = wkv[weight_layer]
            layer_wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0] = pl.slice(
                wkv_scale, [D // MX_GROUP, HEAD_DIM], [weight_layer * (D // MX_GROUP), 0]
            )
            layer_kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(
                kv_norm_weight, [HEAD_DIM], [weight_layer * HEAD_DIM]
            )
            layer_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(
                attn_sink, [LOCAL_H], [weight_layer * LOCAL_H]
            )
            layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN] = wo_a[weight_layer]
            layer_wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0] = wo_a_scale[
                weight_layer
            ]
            layer_wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN] = wo_b[weight_layer]
            layer_wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0] = pl.slice(
                wo_b_scale, [LOCAL_O_WIDTH // MX_GROUP, D], [weight_layer * (LOCAL_O_WIDTH // MX_GROUP), 0]
            )
            if layer < 2:
                decode_swa(
                    x_hc,
                    pre_mix,
                    layer_hc_fn,
                    layer_hc_scale,
                    layer_hc_base,
                    layer_norm_weight,
                    layer_wq_a,
                    layer_wq_a_scale,
                    layer_q_norm,
                    layer_wq_b,
                    layer_wq_b_scale,
                    layer_wkv,
                    layer_wkv_scale,
                    layer_kv_norm,
                    layer_sink,
                    layer_wo_a,
                    layer_wo_a_scale,
                    layer_wo_b,
                    layer_wo_b_scale,
                    base_rope_cos,
                    base_rope_sin,
                    window_slots,
                    window_indices,
                    layer_window_cache,
                    attention_hidden,
                    attention_pre_mix,
                    active_tokens,
                    mesh_window,
                    mesh_signal,
                    rank,
                    2 + 2 * layer,
                    attn_collapsed,
                    attn_sq,
                    False,
                    moe_collapsed,
                    moe_sq,
                )
            elif (layer - 2) % 6 == 0:
                full_source_id = (layer - 2) // 6
                full_compressed_cache = pl.slice(
                    compressed_cache_pool,
                    [compressed_blocks_per_source, C2A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES],
                    [full_source_id * compressed_blocks_per_source, 0, 0, 0],
                )
                full_index_cache = pl.slice(
                    index_cache_pool,
                    [index_blocks_per_source, C2A_STORAGE_ROWS, 1, INDEX_DIM // 2],
                    [full_source_id * index_blocks_per_source, 0, 0, 0],
                )
                full_index_cache_scale = pl.slice(
                    index_cache_scale_pool,
                    [index_blocks_per_source, C2A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP],
                    [full_source_id * index_blocks_per_source, 0, 0, 0],
                )
                full_state_cache = pl.slice(
                    state_cache_pool,
                    [state_blocks_per_source, STATE_CAPACITY, STATE_WIDTH],
                    [full_source_id * state_blocks_per_source, 0, 0],
                )
                full_index_wq_b_scale: pl.Tensor[
                    [Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN
                ] = pl.slice(
                    index_wq_b_scale,
                    [Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM],
                    [(layer - 2) // 6 * (Q_LORA // MX_GROUP), 0],
                )
                full_c2a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = c2a_compressor_wkv[
                    full_source_id
                ]
                full_c2a_compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = c2a_compressor_wgate[
                    full_source_id
                ]
                full_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(
                    compressor_norm_weight, [HEAD_DIM], [full_source_id * HEAD_DIM]
                )
                full_index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ] = index_wk[full_source_id]
                full_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16] = pl.slice(
                    index_norm_weight, [INDEX_DIM], [full_source_id * INDEX_DIM]
                )
                full_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN] = index_wq_b[
                    full_source_id
                ]
                full_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[
                    full_source_id
                ]
                decode_c2a_full(
                    memory_rows,
                    x_hc,
                    pre_mix,
                    layer_hc_fn,
                    layer_hc_scale,
                    layer_hc_base,
                    layer_norm_weight,
                    layer_wq_a,
                    layer_wq_a_scale,
                    layer_q_norm,
                    layer_wq_b,
                    layer_wq_b_scale,
                    layer_wkv,
                    layer_wkv_scale,
                    layer_kv_norm,
                    layer_sink,
                    layer_wo_a,
                    layer_wo_a_scale,
                    layer_wo_b,
                    layer_wo_b_scale,
                    compressed_token_rope_cos,
                    compressed_token_rope_sin,
                    window_slots,
                    window_indices,
                    layer_window_cache,
                    full_compressed_cache,
                    token_to_req_indices,
                    c2a_compressed_lens,
                    full_index_cache,
                    full_index_cache_scale,
                    c2a_index_block_table,
                    position_ids,
                    c2a_rope_cos,
                    c2a_rope_sin,
                    full_c2a_compressor_wkv,
                    full_c2a_compressor_wgate,
                    query_start_loc,
                    state_block_table,
                    full_state_cache,
                    full_compressor_norm,
                    c2a_compressed_slots,
                    full_index_wk,
                    full_index_norm,
                    full_index_wq_b,
                    full_index_wq_b_scale,
                    full_index_weights_proj,
                    topk_indices,
                    attention_hidden,
                    attention_pre_mix,
                    active_tokens,
                    mesh_window,
                    mesh_signal,
                    rank,
                    2 + 2 * layer,
                    attn_collapsed,
                    attn_sq,
                    layer != ENGRAM_LAYERS[1],
                    moe_collapsed,
                    moe_sq,
                )
            else:
                reuse_source_id = (layer - 2) // 6
                reuse_compressed_cache = pl.slice(
                    compressed_cache_pool,
                    [compressed_blocks_per_source, C2A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES],
                    [reuse_source_id * compressed_blocks_per_source, 0, 0, 0],
                )
                decode_c2a_reuse(
                    memory_rows,
                    x_hc,
                    pre_mix,
                    layer_hc_fn,
                    layer_hc_scale,
                    layer_hc_base,
                    layer_norm_weight,
                    layer_wq_a,
                    layer_wq_a_scale,
                    layer_q_norm,
                    layer_wq_b,
                    layer_wq_b_scale,
                    layer_wkv,
                    layer_wkv_scale,
                    layer_kv_norm,
                    layer_sink,
                    layer_wo_a,
                    layer_wo_a_scale,
                    layer_wo_b,
                    layer_wo_b_scale,
                    compressed_token_rope_cos,
                    compressed_token_rope_sin,
                    window_slots,
                    window_indices,
                    layer_window_cache,
                    reuse_compressed_cache,
                    topk_indices,
                    attention_hidden,
                    attention_pre_mix,
                    active_tokens,
                    mesh_window,
                    mesh_signal,
                    rank,
                    2 + 2 * layer,
                    attn_collapsed,
                    attn_sq,
                    True,
                    moe_collapsed,
                    moe_sq,
                )
            ffn_routed_base = weight_layer * N_EXPERTS
            ffn_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(
                hc_ffn_fn, [MIX_HC, HC_DIM], [weight_layer * MIX_HC, 0]
            )
            ffn_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [weight_layer * 3])
            ffn_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(
                hc_ffn_base, [MIX_HC], [weight_layer * MIX_HC]
            )
            layer_ffn_norm: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_weight, [D], [weight_layer * D])
            ffn_gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16] = pl.slice(
                gate_weight, [N_EXPERTS, D], [weight_layer * N_EXPERTS, 0]
            )
            ffn_correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32] = pl.slice(
                correction_bias, [N_EXPERTS], [weight_layer * N_EXPERTS]
            )
            ffn_routed_w13: pl.Tensor[
                [N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8
            ] = pl.slice(
                routed_w13,
                [N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES],
                [ffn_routed_base, 0, 0, 0, 0],
            )
            ffn_routed_w13_scale: pl.Tensor[[N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0] = pl.slice(
                routed_w13_scale, [N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], [ffn_routed_base, 0]
            )
            ffn_routed_w2: pl.Tensor[[N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8] = (
                pl.slice(
                    routed_w2,
                    [N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES],
                    [ffn_routed_base, 0, 0, 0],
                )
            )
            ffn_routed_w2_scale: pl.Tensor[[N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0] = pl.slice(
                routed_w2_scale, [N_EXPERTS, (W2_K // MX_GROUP) * D], [ffn_routed_base, 0]
            )
            ffn_shared_w1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w1[weight_layer]
            ffn_shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = pl.slice(
                shared_w1_scale, [D // MX_GROUP, MOE_INTER], [weight_layer * (D // MX_GROUP), 0]
            )
            ffn_shared_w2: pl.Tensor[[W2_K, D], pl.FP8E4M3FN] = shared_w2[weight_layer]
            ffn_shared_w2_scale: pl.Tensor[[W2_K // MX_GROUP, D], pl.FP8E8M0] = pl.slice(
                shared_w2_scale, [W2_K // MX_GROUP, D], [weight_layer * (W2_K // MX_GROUP), 0]
            )
            ffn_shared_w3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w3[weight_layer]
            ffn_shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = pl.slice(
                shared_w3_scale, [D // MX_GROUP, MOE_INTER], [weight_layer * (D // MX_GROUP), 0]
            )
            _m_out, _m_ids, _m_coeff, _m_cnt, _m_sh_s, _m_rt_s, _m_done = moe_tp(
                attention_hidden,
                attention_pre_mix,
                ffn_hc_fn,
                ffn_hc_scale,
                ffn_hc_base,
                layer_ffn_norm,
                ffn_gate_weight,
                ffn_correction_bias,
                ffn_routed_w13,
                ffn_routed_w13_scale,
                ffn_routed_w2,
                ffn_routed_w2_scale,
                ffn_shared_w1,
                ffn_shared_w1_scale,
                ffn_shared_w2,
                ffn_shared_w2_scale,
                ffn_shared_w3,
                ffn_shared_w3_scale,
                pre_mix,
                x_hc,
                mesh_window,
                mesh_signal,
                rank,
                3 + 2 * layer,
                active_tokens,
                N_EXPERTS,
                TOPK,
                T,
                48,
                moe_collapsed,
                moe_sq,
                attn_collapsed,
                attn_sq,
                layer + 1 != ENGRAM_LAYERS[0] and layer + 1 != ENGRAM_LAYERS[1],
                active_only=True,
            )
    return x_hc, pre_mix, token_rope_cos, token_rope_sin


@pl.jit.inline(auto_scope=False)
def decode_decoder(
    attn_collapsed: pl.Tensor,
    attn_sq: pl.Tensor,
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wkv: pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    token_rope_cos: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32],
    token_rope_sin: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]
    ],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0
        ]
    ],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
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
    routed_w2: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8
    ],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    active_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
):
    x_hc.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    dspark_target_hidden.bind_dynamic(0, T_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    c1a_compressed_slots.bind_dynamic(0, T_DYN)
    c1a_index_block_table.bind_dynamic(0, B_DYN)
    c1a_index_block_table.bind_dynamic(1, FWD_C1A_TABLE_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    tokens = pl.tensor.dim(x_hc, 0)
    position_ids.bind_dynamic(0, T_DYN)
    compressed_token_rope_cos = pl.slice(token_rope_cos, [tokens, ROPE_DIM // 2], [0, 0])
    compressed_token_rope_sin = pl.slice(token_rope_sin, [tokens, ROPE_DIM // 2], [0, 0])
    c1a_compressed_lens = pl.create_tensor([tokens], dtype=pl.INT32)
    capacity = pl.tensor.dim(c1a_index_block_table, 1) * C1A_STORAGE_ROWS
    prepare_compressed_lens(position_ids, c1a_compressed_lens, 0, capacity)
    window_blocks_per_layer = pl.tensor.dim(window_cache_pool, 0) // N_LAYERS
    compressed_blocks_per_source = pl.tensor.dim(compressed_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    index_blocks_per_source = pl.tensor.dim(index_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    attention_hidden = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
    clear_hc_padding(attention_hidden, T)
    moe_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    moe_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    attention_pre_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    topk_indices = pl.create_tensor([tokens, INDEX_TOPK], dtype=pl.INT32)
    memory_rows = pl.create_tensor([32, 65536], dtype=pl.BF16)
    pool_blocks_raw = pl.tensor.dim(c1a_index_block_table, 1) * (BLOCK_SIZE // CANDIDATE_BLOCK_SIZE)
    pool_block_capacity = pl.min(CANDIDATE_TOPK_BLOCKS, pl.max(32, (pool_blocks_raw + 31) // 32 * 32))
    pool_block_ids = pl.create_tensor([tokens, pool_block_capacity], dtype=pl.INT32)
    pool_block_counts = pl.create_tensor([tokens], dtype=pl.INT32)
    # Layer 20 owns the plan. The first refresh fills the sparse key panels.
    # Each of 32 workers handles 4096 keys with 64 payload and four scale bytes.
    pool_plan = pl.create_tensor([5, tokens + 1], dtype=pl.INT32)
    gathered = pl.create_tensor([32, 4096 * (64 + 4) // 4], dtype=pl.FP32)
    for layer in pl.range(20, 40):
        with pl.scope():
            weight_layer = layer % WEIGHT_BANK_SIZE
            layer_window_cache = pl.slice(
                window_cache_pool,
                [window_blocks_per_layer, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES],
                [layer * window_blocks_per_layer, 0, 0, 0],
            )
            layer_source_id = 3
            layer_compressed_cache_units = pl.slice(
                compressed_cache_pool,
                [2 * compressed_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES],
                [layer_source_id * compressed_blocks_per_source, 0, 0, 0],
            )
            layer_compressed_cache = pl.reshape(
                layer_compressed_cache_units,
                [compressed_blocks_per_source, C1A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES],
            )
            layer_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(
                hc_attn_fn, [MIX_HC, HC_DIM], [weight_layer * MIX_HC, 0]
            )
            layer_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [weight_layer * 3])
            layer_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(
                hc_attn_base, [MIX_HC], [weight_layer * MIX_HC]
            )
            layer_norm_weight: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_weight, [D], [weight_layer * D])
            layer_wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN] = wq_a[weight_layer]
            layer_wq_a_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0] = pl.slice(
                wq_a_scale, [D // MX_GROUP, Q_LORA], [weight_layer * (D // MX_GROUP), 0]
            )
            layer_q_norm: pl.Tensor[[Q_LORA], pl.BF16] = pl.slice(
                q_norm_weight, [Q_LORA], [weight_layer * Q_LORA]
            )
            layer_wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN] = wq_b[weight_layer]
            layer_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0] = pl.slice(
                wq_b_scale, [Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], [weight_layer * (Q_LORA // MX_GROUP), 0]
            )
            layer_wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN] = wkv[weight_layer]
            layer_wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0] = pl.slice(
                wkv_scale, [D // MX_GROUP, HEAD_DIM], [weight_layer * (D // MX_GROUP), 0]
            )
            layer_kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(
                kv_norm_weight, [HEAD_DIM], [weight_layer * HEAD_DIM]
            )
            layer_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(
                attn_sink, [LOCAL_H], [weight_layer * LOCAL_H]
            )
            layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN] = wo_a[weight_layer]
            layer_wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0] = wo_a_scale[
                weight_layer
            ]
            layer_wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN] = wo_b[weight_layer]
            layer_wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0] = pl.slice(
                wo_b_scale, [LOCAL_O_WIDTH // MX_GROUP, D], [weight_layer * (LOCAL_O_WIDTH // MX_GROUP), 0]
            )
            if layer == 20:
                full_index_source_id = 3
                full_index_cache_units = pl.slice(
                    index_cache_pool,
                    [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2],
                    [full_index_source_id * index_blocks_per_source, 0, 0, 0],
                )
                full_index_cache = pl.reshape(
                    full_index_cache_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // 2]
                )
                full_index_cache_scale_units = pl.slice(
                    index_cache_scale_pool,
                    [
                        2 * index_blocks_per_source,
                        COMPRESSED_POOL_UNIT_ROWS,
                        1,
                        INDEX_DIM // INDEX_CACHE_GROUP,
                    ],
                    [full_index_source_id * index_blocks_per_source, 0, 0, 0],
                )
                full_index_cache_scale = pl.reshape(
                    full_index_cache_scale_units,
                    [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP],
                )
                full_index_wq_b_scale: pl.Tensor[
                    [Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN
                ] = pl.slice(
                    index_wq_b_scale, [Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], [3 * (Q_LORA // MX_GROUP), 0]
                )
                full_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(
                    compressor_norm_weight, [HEAD_DIM], [layer_source_id * HEAD_DIM]
                )
                full_index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ] = index_wk[
                    full_index_source_id
                ]
                full_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16] = pl.slice(
                    index_norm_weight, [INDEX_DIM], [full_index_source_id * INDEX_DIM]
                )
                full_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN] = index_wq_b[
                    full_index_source_id
                ]
                full_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[
                    full_index_source_id
                ]
                decode_c1a_full(
                    memory_rows,
                    x_hc,
                    pre_mix,
                    layer_hc_fn,
                    layer_hc_scale,
                    layer_hc_base,
                    layer_norm_weight,
                    layer_wq_a,
                    layer_wq_a_scale,
                    layer_q_norm,
                    layer_wq_b,
                    layer_wq_b_scale,
                    layer_wkv,
                    layer_wkv_scale,
                    layer_kv_norm,
                    layer_sink,
                    layer_wo_a,
                    layer_wo_a_scale,
                    layer_wo_b,
                    layer_wo_b_scale,
                    compressed_token_rope_cos,
                    compressed_token_rope_sin,
                    window_slots,
                    window_indices,
                    layer_window_cache,
                    layer_compressed_cache,
                    token_to_req_indices,
                    c1a_compressed_lens,
                    full_index_cache,
                    full_index_cache_scale,
                    c1a_index_block_table,
                    compressed_token_rope_cos,
                    compressed_token_rope_sin,
                    c1a_compressor_wkv,
                    full_compressor_norm,
                    c1a_compressed_slots,
                    full_index_wk,
                    full_index_norm,
                    full_index_wq_b,
                    full_index_wq_b_scale,
                    full_index_weights_proj,
                    topk_indices,
                    pool_block_ids,
                    pool_block_counts,
                    pool_plan,
                    attention_hidden,
                    attention_pre_mix,
                    active_tokens,
                    mesh_window,
                    mesh_signal,
                    rank,
                    2 + 2 * layer,
                    attn_collapsed,
                    attn_sq,
                    True,
                    moe_collapsed,
                    moe_sq,
                )
            elif (layer - 20) % 4 == 0:
                reindex_index_source_id = (layer - 24) // 4 + 4
                reindex_index_cache_units = pl.slice(
                    index_cache_pool,
                    [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2],
                    [layer_source_id * index_blocks_per_source, 0, 0, 0],
                )
                reindex_index_cache = pl.reshape(
                    reindex_index_cache_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // 2]
                )
                reindex_index_cache_scale_units = pl.slice(
                    index_cache_scale_pool,
                    [
                        2 * index_blocks_per_source,
                        COMPRESSED_POOL_UNIT_ROWS,
                        1,
                        INDEX_DIM // INDEX_CACHE_GROUP,
                    ],
                    [layer_source_id * index_blocks_per_source, 0, 0, 0],
                )
                reindex_index_cache_scale = pl.reshape(
                    reindex_index_cache_scale_units,
                    [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP],
                )
                reindex_index_wq_b_scale: pl.Tensor[
                    [Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN
                ] = pl.slice(
                    index_wq_b_scale,
                    [Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM],
                    [((layer - 24) // 4 + 4) * (Q_LORA // MX_GROUP), 0],
                )
                reindex_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN] = index_wq_b[
                    reindex_index_source_id
                ]
                reindex_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[
                    reindex_index_source_id
                ]
                decode_c1a_reindex(
                    memory_rows,
                    x_hc,
                    pre_mix,
                    layer_hc_fn,
                    layer_hc_scale,
                    layer_hc_base,
                    layer_norm_weight,
                    layer_wq_a,
                    layer_wq_a_scale,
                    layer_q_norm,
                    layer_wq_b,
                    layer_wq_b_scale,
                    layer_wkv,
                    layer_wkv_scale,
                    layer_kv_norm,
                    layer_sink,
                    layer_wo_a,
                    layer_wo_a_scale,
                    layer_wo_b,
                    layer_wo_b_scale,
                    compressed_token_rope_cos,
                    compressed_token_rope_sin,
                    window_slots,
                    window_indices,
                    layer_window_cache,
                    layer_compressed_cache,
                    token_to_req_indices,
                    c1a_compressed_lens,
                    reindex_index_cache,
                    reindex_index_cache_scale,
                    c1a_index_block_table,
                    pool_block_ids,
                    pool_block_counts,
                    pool_plan,
                    gathered,
                    layer,
                    reindex_index_wq_b,
                    reindex_index_wq_b_scale,
                    reindex_index_weights_proj,
                    topk_indices,
                    attention_hidden,
                    attention_pre_mix,
                    active_tokens,
                    mesh_window,
                    mesh_signal,
                    rank,
                    2 + 2 * layer,
                    attn_collapsed,
                    attn_sq,
                    True,
                    moe_collapsed,
                    moe_sq,
                )
            else:
                decode_c1a_reuse(
                    memory_rows,
                    x_hc,
                    pre_mix,
                    layer_hc_fn,
                    layer_hc_scale,
                    layer_hc_base,
                    layer_norm_weight,
                    layer_wq_a,
                    layer_wq_a_scale,
                    layer_q_norm,
                    layer_wq_b,
                    layer_wq_b_scale,
                    layer_wkv,
                    layer_wkv_scale,
                    layer_kv_norm,
                    layer_sink,
                    layer_wo_a,
                    layer_wo_a_scale,
                    layer_wo_b,
                    layer_wo_b_scale,
                    compressed_token_rope_cos,
                    compressed_token_rope_sin,
                    window_slots,
                    window_indices,
                    layer_window_cache,
                    layer_compressed_cache,
                    topk_indices,
                    attention_hidden,
                    attention_pre_mix,
                    active_tokens,
                    mesh_window,
                    mesh_signal,
                    rank,
                    2 + 2 * layer,
                    attn_collapsed,
                    attn_sq,
                    True,
                    moe_collapsed,
                    moe_sq,
                )
            ffn_routed_base = weight_layer * N_EXPERTS
            ffn_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(
                hc_ffn_fn, [MIX_HC, HC_DIM], [weight_layer * MIX_HC, 0]
            )
            ffn_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [weight_layer * 3])
            ffn_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(
                hc_ffn_base, [MIX_HC], [weight_layer * MIX_HC]
            )
            layer_ffn_norm: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_weight, [D], [weight_layer * D])
            ffn_gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16] = pl.slice(
                gate_weight, [N_EXPERTS, D], [weight_layer * N_EXPERTS, 0]
            )
            ffn_correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32] = pl.slice(
                correction_bias, [N_EXPERTS], [weight_layer * N_EXPERTS]
            )
            ffn_routed_w13: pl.Tensor[
                [N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8
            ] = pl.slice(
                routed_w13,
                [N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES],
                [ffn_routed_base, 0, 0, 0, 0],
            )
            ffn_routed_w13_scale: pl.Tensor[[N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0] = pl.slice(
                routed_w13_scale, [N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], [ffn_routed_base, 0]
            )
            ffn_routed_w2: pl.Tensor[[N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8] = (
                pl.slice(
                    routed_w2,
                    [N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES],
                    [ffn_routed_base, 0, 0, 0],
                )
            )
            ffn_routed_w2_scale: pl.Tensor[[N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0] = pl.slice(
                routed_w2_scale, [N_EXPERTS, (W2_K // MX_GROUP) * D], [ffn_routed_base, 0]
            )
            ffn_shared_w1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w1[weight_layer]
            ffn_shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = pl.slice(
                shared_w1_scale, [D // MX_GROUP, MOE_INTER], [weight_layer * (D // MX_GROUP), 0]
            )
            ffn_shared_w2: pl.Tensor[[W2_K, D], pl.FP8E4M3FN] = shared_w2[weight_layer]
            ffn_shared_w2_scale: pl.Tensor[[W2_K // MX_GROUP, D], pl.FP8E8M0] = pl.slice(
                shared_w2_scale, [W2_K // MX_GROUP, D], [weight_layer * (W2_K // MX_GROUP), 0]
            )
            ffn_shared_w3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w3[weight_layer]
            ffn_shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = pl.slice(
                shared_w3_scale, [D // MX_GROUP, MOE_INTER], [weight_layer * (D // MX_GROUP), 0]
            )
            moe_tp(
                attention_hidden,
                attention_pre_mix,
                ffn_hc_fn,
                ffn_hc_scale,
                ffn_hc_base,
                layer_ffn_norm,
                ffn_gate_weight,
                ffn_correction_bias,
                ffn_routed_w13,
                ffn_routed_w13_scale,
                ffn_routed_w2,
                ffn_routed_w2_scale,
                ffn_shared_w1,
                ffn_shared_w1_scale,
                ffn_shared_w2,
                ffn_shared_w2_scale,
                ffn_shared_w3,
                ffn_shared_w3_scale,
                pre_mix,
                x_hc,
                mesh_window,
                mesh_signal,
                rank,
                3 + 2 * layer,
                active_tokens,
                N_EXPERTS,
                TOPK,
                T,
                48,
                moe_collapsed,
                moe_sq,
                attn_collapsed,
                attn_sq,
                layer + 1 < N_LAYERS,
                active_only=True,
            )
        # This residual enters the next layer's attention.
        target_layer = layer + 1
        if target_layer >= DSPARK_TARGET_LAYER_IDS[0] and target_layer <= DSPARK_LAST_TARGET_LAYER:
            target_column = (target_layer - DSPARK_TARGET_LAYER_IDS[0]) * D
            (x_hc, dspark_target_hidden), _capture_tid = pl.spmd_submit(
                capture_dspark_target_hidden,
                x_hc,
                dspark_target_hidden,
                active_tokens,
                target_column,
                core_num=pl.min(MOE_TOKENS, 64),
            )
    return x_hc


@pl.jit.inline(auto_scope=False)
def decode_fwd(
    eng_rows: pl.Tensor[[32, ENGRAM_K], pl.FP8E4M3FN],
    eng_codes: pl.Tensor[[32, ENGRAM_K // 32], pl.FP8E8M0],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    engram_kv_window: pl.InOut[pld.DistributedTensor[[ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], pl.BF16]],
    engram_signal: pl.InOut[pld.DistributedTensor[[TP_SIZE, 1], pl.INT32]],
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wkv: pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]
    ],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0
        ]
    ],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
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
    routed_w2: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8
    ],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    active_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
):
    """Run the decode backbone and retain final HC state in the input buffers."""
    compressed_token_rope_cos = pl.create_tensor([DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    compressed_token_rope_sin = pl.create_tensor([DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    attn_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    attn_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    encoder_hidden, encoder_pre_mix, token_cos, token_sin = decode_encoder(
        attn_collapsed,
        attn_sq,
        eng_rows,
        eng_codes,
        engram_wkv,
        engram_wkv_scale,
        engram_weight,
        engram_kv_window,
        engram_signal,
        x_hc,
        pre_mix,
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
        compressed_token_rope_cos,
        compressed_token_rope_sin,
        window_slots,
        window_indices,
        window_cache_pool,
        compressed_cache_pool,
        token_to_req_indices,
        position_ids,
        index_cache_pool,
        index_cache_scale_pool,
        c2a_index_block_table,
        c2a_compressor_wkv,
        c2a_compressor_wgate,
        c1a_compressor_wkv,
        query_start_loc,
        state_block_table,
        state_cache_pool,
        compressor_norm_weight,
        c2a_compressed_slots,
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
        active_tokens,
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
    result = decode_decoder(
        attn_collapsed,
        attn_sq,
        encoder_hidden,
        encoder_pre_mix,
        dspark_target_hidden,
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
        token_cos,
        token_sin,
        window_slots,
        window_indices,
        window_cache_pool,
        compressed_cache_pool,
        token_to_req_indices,
        position_ids,
        index_cache_pool,
        index_cache_scale_pool,
        c1a_index_block_table,
        c2a_compressor_wkv,
        c2a_compressor_wgate,
        c1a_compressor_wkv,
        query_start_loc,
        state_block_table,
        state_cache_pool,
        compressor_norm_weight,
        c1a_compressed_slots,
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
        active_tokens,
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
    return result, encoder_pre_mix
