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
"""C2A reuse prefill and local EP MoE layer."""

import argparse

import pypto.language as pl
import pypto.language.distributed as pld
import torch

import config as C

_shape_parser = argparse.ArgumentParser(add_help=False)
_shape_parser.add_argument("--tokens", type=int, default=512)
_shape_options = _shape_parser.parse_known_args()[0]
if C.EP_SIZE % C.CP_SIZE:
    raise ValueError("prefill layer requires EP = DP * CP")
_chunk = (_shape_options.tokens + 2 * C.CP_SIZE - 1) // (2 * C.CP_SIZE)
LOCAL_CAPACITY = max(
    max(0, min(_chunk, _shape_options.tokens - rank * _chunk))
    + max(0, min(_chunk, _shape_options.tokens - (2 * C.CP_SIZE - 1 - rank) * _chunk))
    for rank in range(C.CP_SIZE)
)
C.set_moe_tokens((LOCAL_CAPACITY + 15) // 16 * 16)

from config import (
    CP_SIGNAL_STRIDE,
    CACHE_ROWS_DYN, HIST_DYN, MAIN_DYN,
    FLASH as M, CP_SIZE, EP_SIZE, RANKS_DYN, LOCAL_T_DYN, T_DYN, ORI_BLOCKS_DYN, CMP_BLOCKS_DYN,
    PREFILL_MAX_TOKENS, WINDOW_CACHE_BYTES, COMPRESSED_CACHE_BYTES, MOE_TOKENS,
)
from prefill_c1a_reuse import (
    l2_prefill_c1a_reuse, l2_prefill_c1a_reuse_cp, l3_prefill_c1a_reuse, l3_prefill_c1a_reuse_cp,
    prefill_reuse_bytes,
)
from prefill_c2a_full import build_c2a_specs
from prefill_c2a_full import golden_c2a_prefill
from prefill_moe import (
    N_LOCAL_EXPERTS, prefill_moe, build_tensor_specs as build_moe_specs, golden_prefill_moe,
)
from mega_moe import MX_PACKED_LANE_COLS, MX_W1_PACKED_ROWS, MX_W2_PACKED_ROWS, MX_W3_PACKED_ROWS, workspace_layout
from hc import golden_prefill_attention_hc


# model config
D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
Q_LORA = M.q_lora_rank
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
O_LORA = M.o_lora_rank
INDEX_TOPK = M.index_topk
MOE_INTER = M.moe_intermediate_size
N_EXPERTS = EP_SIZE * N_LOCAL_EXPERTS
TOPK = M.num_experts_per_tok
MX_GROUP = M.weight_block_size[0]
MOE_WORKSPACE_BYTES, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET = workspace_layout(
    EP_SIZE, N_LOCAL_EXPERTS, MOE_TOKENS, TOPK, D, MOE_INTER, input_rows=LOCAL_CAPACITY,
)


@pl.jit(auto_scope=False)
def l2_prefill_layer_ffn(
    attn_output: pl.Tensor[[LOCAL_T_DYN, D], pl.BF16],
    attn_residual: pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.BF16],
    attn_post_mix: pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32],
    attn_residual_mix: pl.Tensor[[LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32],
    attn_pre_mix: pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    w_ffn_norm: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[N_LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    routed_w2: pl.Tensor[[N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN],
    routed_w3: pl.Tensor[[N_LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8],
    routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    moe_workspace: pld.DistributedTensor,
    num_tokens: pl.Tensor[[1], pl.INT32],
    output: pl.Out[pl.Tensor[[LOCAL_T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
):
    attn_output.bind_dynamic(0, LOCAL_T_DYN)
    active = pl.read(num_tokens, [0])
    pl.system.set_outer_calendar_hash(pl.cast(pl.tensor.dim(attn_output, 0), pl.INT64) * 1315423911 + active)
    completed = prefill_moe(
        attn_output, attn_residual, attn_pre_mix, attn_post_mix, attn_residual_mix,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, w_ffn_norm,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix,
        gate_weight, correction_bias,
        routed_w1, routed_w1_scale, routed_w2, routed_w2_scale, routed_w3, routed_w3_scale,
        shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
        output, moe_workspace, active, LOCAL_CAPACITY, pl.system.task_invalid(),
        payload_offset=MOE_INPUT_PAYLOAD_OFFSET, scale_offset=MOE_INPUT_SCALE_OFFSET,
        capacity=LOCAL_CAPACITY, local_experts=N_LOCAL_EXPERTS, active_prefix_only=False,
    )


@pl.jit.host
def l3_prefill_layer(
    # HC input and weights.
    previous: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, D], pl.BF16]],
    residual: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    prev_post_mix: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    prev_residual_mix: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    pre_mix: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    hc_attn_fn: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[EP_SIZE, pl.Tensor[[3], pl.FP32]],
    hc_attn_base: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC], pl.FP32]],
    w_attn_norm: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    # Q projection weights.
    wq_a: pl.Array[EP_SIZE, pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[EP_SIZE, pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0]],
    wq_norm: pl.Array[EP_SIZE, pl.Tensor[[Q_LORA], pl.BF16]],
    wq_b: pl.Array[EP_SIZE, pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[EP_SIZE, pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0]],
    # KV projection weights and attention sink.
    wkv: pl.Array[EP_SIZE, pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[EP_SIZE, pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0]],
    wkv_norm: pl.Array[EP_SIZE, pl.Tensor[[HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_H], pl.FP32]],
    # Output projection weights.
    wo_a: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16]],
    wo_b: pl.Array[EP_SIZE, pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16]],
    history_slots: pl.Array[EP_SIZE, pl.Tensor[[HIST_DYN], pl.INT32]],
    main_slots: pl.Array[EP_SIZE, pl.Tensor[[MAIN_DYN], pl.INT32]],
    q_window_indices: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, 128], pl.INT32]],
    q_gathered_indices: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_rope_sin: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_write_slots: pl.Array[EP_SIZE, pl.Tensor[[T_DYN], pl.INT64]],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    compressed_cache: pl.Array[EP_SIZE, pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    hc_ffn_fn: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[EP_SIZE, pl.Tensor[[3], pl.FP32]],
    hc_ffn_base: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC], pl.FP32]],
    w_ffn_norm: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    gate_weight: pl.Array[EP_SIZE, pl.Tensor[[N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[EP_SIZE, pl.Tensor[[N_EXPERTS], pl.FP32]],
    routed_w1: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    routed_w2: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0]],
    routed_w3: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    shared_w1: pl.Array[EP_SIZE, pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0]],
    shared_w2: pl.Array[EP_SIZE, pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0]],
    shared_w3: pl.Array[EP_SIZE, pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0]],
    window_cache: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    # Outputs.
    kv_hidden: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, D], pl.BF16]]],
    attn_output: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, D], pl.BF16]]],
    attn_residual: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]]],
    attn_post_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]]],
    attn_residual_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]]],
    attn_pre_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]]],
    output: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, D], pl.BF16]]],
    next_residual: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]]],
    next_post_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]]],
    next_residual_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]]],
    next_pre_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]]],
):
    moe_workspace_buf = pld.alloc_window_buffer([MOE_WORKSPACE_BYTES], dtype=pl.UINT8)


    for rank in pl.range(pld.world_size()):
        rank_wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN] = wq_a_scale[rank]
        rank_wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wq_b_scale[rank]
        rank_wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wkv_scale[rank]
        l2_prefill_c1a_reuse(
            previous[rank], residual[rank], prev_post_mix[rank], prev_residual_mix[rank], pre_mix[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], w_attn_norm[rank],
            wq_a[rank], rank_wq_a_scale, wq_norm[rank], wq_b[rank], rank_wq_b_scale,
            wkv[rank], rank_wkv_scale, wkv_norm[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            history_slots[rank], main_slots[rank], q_window_indices[rank],
            q_gathered_indices[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_cache[rank], window_cache[rank],
            kv_hidden[rank],
            attn_output[rank], attn_residual[rank], attn_post_mix[rank], attn_residual_mix[rank], attn_pre_mix[rank],
            device=rank,
        )
        moe_workspace = pld.window(moe_workspace_buf, [MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
        # Per-rank MX_B_NN scale views.
        routed_w1_scale_r: pl.Tensor[
            [N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN
        ] = routed_w1_scale[rank]
        routed_w2_scale_r: pl.Tensor[
            [N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN
        ] = routed_w2_scale[rank]
        routed_w3_scale_r: pl.Tensor[
            [N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN
        ] = routed_w3_scale[rank]
        shared_w1_scale_r: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w1_scale[rank]
        shared_w2_scale_r: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN] = shared_w2_scale[rank]
        shared_w3_scale_r: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w3_scale[rank]
        l2_prefill_layer_ffn(
            attn_output[rank], attn_residual[rank], attn_post_mix[rank], attn_residual_mix[rank], attn_pre_mix[rank],
            hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
            w_ffn_norm[rank], gate_weight[rank], correction_bias[rank],
            routed_w1[rank], routed_w1_scale_r, routed_w2[rank], routed_w2_scale_r,
            routed_w3[rank], routed_w3_scale_r, shared_w1[rank], shared_w1_scale_r,
            shared_w2[rank], shared_w2_scale_r, shared_w3[rank], shared_w3_scale_r,
            moe_workspace, kv_token_count[rank], output[rank], next_residual[rank], next_post_mix[rank],
            next_residual_mix[rank],
            next_pre_mix[rank], device=rank,
        )


@pl.jit.host
def l3_prefill_layer_cp(
    # HC input and weights.
    previous: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, D], pl.BF16]],
    residual: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.BF16]],
    prev_post_mix: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
    prev_residual_mix: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    pre_mix: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]],
    hc_attn_fn: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[EP_SIZE, pl.Tensor[[3], pl.FP32]],
    hc_attn_base: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC], pl.FP32]],
    w_attn_norm: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    # Q projection weights.
    wq_a: pl.Array[EP_SIZE, pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[EP_SIZE, pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0]],
    wq_norm: pl.Array[EP_SIZE, pl.Tensor[[Q_LORA], pl.BF16]],
    wq_b: pl.Array[EP_SIZE, pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[EP_SIZE, pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0]],
    # KV projection weights and attention sink.
    wkv: pl.Array[EP_SIZE, pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[EP_SIZE, pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0]],
    wkv_norm: pl.Array[EP_SIZE, pl.Tensor[[HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_H], pl.FP32]],
    # Output projection weights.
    wo_a: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16]],
    wo_b: pl.Array[EP_SIZE, pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16]],
    # Local Q metadata.
    q_rope_cos: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32]],
    q_rope_sin: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, ROPE_DIM // 2], pl.FP32]],
    history_slots: pl.Array[EP_SIZE, pl.Tensor[[HIST_DYN], pl.INT32]],
    main_slots: pl.Array[EP_SIZE, pl.Tensor[[MAIN_DYN], pl.INT32]],
    q_window_indices: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, 128], pl.INT32]],
    q_gathered_indices: pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, INDEX_TOPK], pl.INT32]],
    q_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    # Global KV metadata and cache.
    kv_rope_cos: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_rope_sin: pl.Array[EP_SIZE, pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32]],
    kv_write_slots: pl.Array[EP_SIZE, pl.Tensor[[T_DYN], pl.INT64]],
    kv_token_count: pl.Tensor[[RANKS_DYN, 1], pl.INT32],
    compressed_cache: pl.Array[EP_SIZE, pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    kv_restore_indices: pl.Array[EP_SIZE, pl.Tensor[[T_DYN], pl.INT32]],
    hc_ffn_fn: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    attention_epoch: pl.Scalar[pl.INT32],
    hc_ffn_scale: pl.Array[EP_SIZE, pl.Tensor[[3], pl.FP32]],
    hc_ffn_base: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC], pl.FP32]],
    w_ffn_norm: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    gate_weight: pl.Array[EP_SIZE, pl.Tensor[[N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[EP_SIZE, pl.Tensor[[N_EXPERTS], pl.FP32]],
    routed_w1: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    routed_w2: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0]],
    routed_w3: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS], pl.UINT8]],
    routed_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    shared_w1: pl.Array[EP_SIZE, pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0]],
    shared_w2: pl.Array[EP_SIZE, pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0]],
    shared_w3: pl.Array[EP_SIZE, pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0]],
    window_cache: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]]],
    # Outputs.
    kv_hidden: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, D], pl.BF16]]],
    attn_output: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, D], pl.BF16]]],
    attn_residual: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.BF16]]],
    attn_post_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]]],
    attn_residual_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32]]],
    attn_pre_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]]],
    output: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, D], pl.BF16]]],
    next_residual: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.BF16]]],
    next_post_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]]],
    next_residual_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, HC_MULT], pl.FP32]]],
    next_pre_mix: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, 1], pl.FP32]]],
):
    moe_workspace_buf = pld.alloc_window_buffer([MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
    cp_hidden_buffer = pld.alloc_window_buffer([PREFILL_MAX_TOKENS, HEAD_DIM], dtype=pl.BF16)
    cp_arrived_buffer = pld.alloc_window_buffer([CP_SIZE, CP_SIGNAL_STRIDE], dtype=pl.INT32)


    for rank in pl.range(pld.world_size()):
        cp_hidden_window = pld.window(cp_hidden_buffer, [PREFILL_MAX_TOKENS, HEAD_DIM], dtype=pl.BF16)
        cp_hidden_arrived = pld.window(cp_arrived_buffer, [CP_SIZE, CP_SIGNAL_STRIDE], dtype=pl.INT32)
        rank_wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN] = wq_a_scale[rank]
        rank_wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wq_b_scale[rank]
        rank_wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN] = wkv_scale[rank]
        l2_prefill_c1a_reuse_cp(
            previous[rank], residual[rank], prev_post_mix[rank], prev_residual_mix[rank], pre_mix[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], w_attn_norm[rank],
            wq_a[rank], rank_wq_a_scale, wq_norm[rank], wq_b[rank], rank_wq_b_scale,
            wkv[rank], rank_wkv_scale, wkv_norm[rank], attn_sink[rank],
            wo_a[rank], wo_a_scale[rank], wo_b[rank], wo_b_scale[rank],
            q_rope_cos[rank], q_rope_sin[rank],
            history_slots[rank], main_slots[rank], q_window_indices[rank],
            q_gathered_indices[rank], q_token_count[rank],
            kv_rope_cos[rank], kv_rope_sin[rank], kv_write_slots[rank], kv_token_count[rank],
            compressed_cache[rank],
            cp_hidden_window, cp_hidden_arrived, kv_restore_indices[rank], rank, attention_epoch,
            window_cache[rank], kv_hidden[rank],
            attn_output[rank], attn_residual[rank], attn_post_mix[rank], attn_residual_mix[rank], attn_pre_mix[rank],
            device=rank,
        )
        moe_workspace = pld.window(moe_workspace_buf, [MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
        # Per-rank MX_B_NN scale views.
        routed_w1_scale_r: pl.Tensor[
            [N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN
        ] = routed_w1_scale[rank]
        routed_w2_scale_r: pl.Tensor[
            [N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN
        ] = routed_w2_scale[rank]
        routed_w3_scale_r: pl.Tensor[
            [N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN
        ] = routed_w3_scale[rank]
        shared_w1_scale_r: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w1_scale[rank]
        shared_w2_scale_r: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN] = shared_w2_scale[rank]
        shared_w3_scale_r: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w3_scale[rank]
        l2_prefill_layer_ffn(
            attn_output[rank], attn_residual[rank], attn_post_mix[rank], attn_residual_mix[rank], attn_pre_mix[rank],
            hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank],
            w_ffn_norm[rank], gate_weight[rank], correction_bias[rank],
            routed_w1[rank], routed_w1_scale_r, routed_w2[rank], routed_w2_scale_r,
            routed_w3[rank], routed_w3_scale_r, shared_w1[rank], shared_w1_scale_r,
            shared_w2[rank], shared_w2_scale_r, shared_w3[rank], shared_w3_scale_r,
            moe_workspace, q_token_count[rank], output[rank], next_residual[rank], next_post_mix[rank],
            next_residual_mix[rank],
            next_pre_mix[rank], device=rank,
        )


def build_layer_specs(args, entry):
    """Compose attention fixtures with the shared MoE weight fixture."""
    attention = l3_prefill_c1a_reuse if CP_SIZE == 1 else l3_prefill_c1a_reuse_cp
    specs = build_c2a_specs(args, attention, mode="reuse")
    from golden import TensorSpec

    attention_names = {
        "output": "attn_output", "next_residual": "attn_residual", "next_pre_mix": "attn_pre_mix",
        "next_post_mix": "attn_post_mix", "next_residual_mix": "attn_residual_mix",
    }
    for spec in specs.copy():
        if spec.name in attention_names:
            specs.append(TensorSpec(spec.name, spec.shape, spec.dtype, resident="stacked"))
            spec.name = attention_names[spec.name]
    for spec in build_moe_specs(MOE_TOKENS):
        if spec.name in ("x_hc", "pre_mix", "num_tokens", "moe_epoch", "next_pre_mix"):
            continue
        if spec.name == "norm_weight":
            spec.name = "w_ffn_norm"
        spec.resident = "stacked"
        specs.append(spec)
    by_name = {spec.name: spec for spec in specs}
    return [by_name[name] for name in entry.param_names]


def layer_moe_tensors(tensors, attention):
    return dict(
        tensors, previous=attention["attn_output"], residual=attention["attn_residual"],
        prev_post_mix=attention["attn_post_mix"], prev_residual_mix=attention["attn_residual_mix"],
        pre_mix=attention["attn_pre_mix"], norm_weight=tensors["w_ffn_norm"],
        num_tokens=tensors["q_token_count" if CP_SIZE > 1 else "kv_token_count"].flatten(),
    )


def golden_layer(tensors):
    attention = dict(
        tensors, output=tensors["attn_output"], next_residual=tensors["attn_residual"],
        next_post_mix=tensors["attn_post_mix"], next_residual_mix=tensors["attn_residual_mix"],
        next_pre_mix=tensors["attn_pre_mix"],
    )
    golden_prefill_attention_hc(attention, lambda values: golden_c2a_prefill(values, mode="reuse"))
    golden_prefill_moe(layer_moe_tensors(tensors, tensors))


class LayerMoeReference:
    """Cache the MoE reference evaluated on the device's attention outputs."""

    def __init__(self):
        self.source = None
        self.values = None

    def evaluate(self, inputs, actual_outputs):
        if self.source is not actual_outputs:
            moe = layer_moe_tensors(inputs, actual_outputs)
            for name in ("output", "next_residual", "next_post_mix", "next_residual_mix", "next_pre_mix"):
                moe[name] = torch.zeros_like(actual_outputs[name])
            golden_prefill_moe(moe)
            self.source, self.values = actual_outputs, moe
        return self.values

    def compare(self, name, check, *, end_to_end_bound=None):
        """Apply the supplied stage comparator and optional end-to-end relative L2 bound."""
        def compare(actual, expected, *, inputs, actual_outputs, **kwargs):
            forced = self.evaluate(inputs, actual_outputs)[name]
            valid, message = check(actual, forced, inputs=inputs, actual_outputs=actual_outputs, **kwargs)
            if not valid or end_to_end_bound is None:
                return valid, message
            count_name = "q_token_count" if CP_SIZE > 1 else "kv_token_count"
            for rank in range(EP_SIZE):
                count = int(inputs[count_name][rank, 0])
                if name == "output" and bool(actual[rank, count:].count_nonzero()):
                    return False, f"rank {rank} has nonzero inactive MoE output"
                value, target = actual[rank, :count].float(), expected[rank, :count].float()
                difference = torch.linalg.vector_norm(value - target)
                relative = difference / torch.linalg.vector_norm(target).clamp_min(1e-12)
                if not bool(torch.isfinite(relative)) or float(relative) > end_to_end_bound:
                    return False, f"rank {rank}: end-to-end relative L2 {float(relative):.6g} > {end_to_end_bound}"
            return True, "stage and end-to-end precision checks passed"
        return compare


if __name__ == "__main__":
    from golden import mapped_pool_ratio_allclose, ratio_allclose, ratio_reldiff, run
    from quant import packed_cache_compare
    from pypto.ir import DistributedConfig

    from utils import GIB, parse_prefill_groups, prefill_ring_heap

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", default=None)
    parser.add_argument("--cp", type=int, default=CP_SIZE, choices=[1, 2, 4, 8])
    parser.add_argument("--dp", type=int, default=EP_SIZE // CP_SIZE, choices=[1, 2, 4, 8])
    parser.add_argument("--ep", type=int, default=EP_SIZE, choices=[2, 4, 8])
    parser.add_argument("--tokens", type=int, default=_shape_options.tokens, help="token capacity per DP group")
    parser.add_argument("--requests", type=int, default=1, help="request count per DP when query-lens is omitted")
    parser.add_argument("--query-lens", type=parse_prefill_groups, help="request lengths, e.g. '17,15;32'")
    parser.add_argument("--start-pos", type=parse_prefill_groups, help="request prefix lengths, e.g. '127,0;256'")
    parser.add_argument("--case", choices=["normal", "prefix"], default="normal")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--enable-dep-gen", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, default=0, choices=range(5))
    parser.set_defaults(dp_tokens=None)
    args = parser.parse_args()
    if args.dp * CP_SIZE != EP_SIZE:
        parser.error("EP must equal DP * CP")
    if not 1 <= args.tokens <= PREFILL_MAX_TOKENS:
        parser.error(f"tokens must be in [1, {PREFILL_MAX_TOKENS}]")
    devices = list(range(EP_SIZE)) if args.device is None else [int(value) for value in args.device.split(",")]
    if len(devices) != EP_SIZE or len(set(devices)) != EP_SIZE:
        parser.error("provide one distinct device per EP rank")
    torch.set_num_threads(8)
    entry = l3_prefill_layer if CP_SIZE == 1 else l3_prefill_layer_cp
    moe_reference = LayerMoeReference()
    specs = build_layer_specs(args, entry)
    # The attention and FFN run as separate L2 graphs with a shared heap limit.
    heap = prefill_ring_heap(prefill_reuse_bytes(specs, args), minimum=4 * GIB)
    result = run(
        a5_default_runtime="host_build_graph",
        fn=entry, specs=specs, golden_fn=golden_layer,
        compare_fn={
            "kv_hidden": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
            "attn_output": ratio_allclose(atol=1e-2, rtol=1.0 / 128),
            "attn_residual": ratio_allclose(atol=5e-4, rtol=8e-3),
            "attn_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "attn_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "attn_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "window_cache": packed_cache_compare(
                mapped_pool_ratio_allclose(
                    "kv_write_slots", pool_name="window_cache",
                    mapping_shape=(len(devices), args.tokens), block_size=128, leading_rank_axis=True,
                    atol=0.0, rtol=0.0, max_error_ratio=0.01,
                ),
                mapped_pool_ratio_allclose(
                    "kv_write_slots", pool_name="window_cache scale",
                    mapping_shape=(len(devices), args.tokens), block_size=128, leading_rank_axis=True,
                    atol=0.0, rtol=0.0, max_error_ratio=0.0,
                ),
                fp4=False,
            ),
            "next_residual": moe_reference.compare("next_residual", ratio_allclose(atol=5e-4, rtol=8e-3)),
            "next_pre_mix": moe_reference.compare("next_pre_mix", ratio_allclose(atol=2.5e-5, rtol=5e-3)),
            "next_post_mix": moe_reference.compare("next_post_mix", ratio_allclose(atol=2.5e-5, rtol=5e-3)),
            "next_residual_mix": moe_reference.compare("next_residual_mix", ratio_allclose(atol=2.5e-5, rtol=5e-3)),
            "output": moe_reference.compare("output", ratio_reldiff(diff_thd=3e-3, pct_thd=0.02), end_to_end_bound=0.15),
        },
        compile_only=args.compile_only, runtime_dir=args.runtime_dir, save_data=args.save_data, golden_data=args.golden_data,
        config=dict(
            backend_type=args.backend_type,
            execution_mode=False,
            distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
            ring_heap=heap,
            enable_dep_gen=args.enable_dep_gen, enable_chip_swimlane=args.enable_chip_swimlane,
        ),
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
