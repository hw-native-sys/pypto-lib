# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Execute three BF16/W8A8 drafter blocks with independent TP/EP16 windows."""

import pypto.language as pl
import pypto.language.distributed as pld

from config import EP_SIZE, LOCAL_T_DYN, QA_KV_DTYPE, T_DYN, TP_SIZE, DSPARK as S, FLASH as M
from dspark_attention import draft_attention
from hc import hc_decode_mixes, hc_head, hc_head_norm_qkv_decode
from lm_head import GROUP_LOGIT_ROWS, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD, _final_norm, lm_head_with_sampling
from moe import clear_moe_signals, moe_sublayer, prefill_ffn_restore
from o_proj import ATTN_PARTIAL_WIDTH, decode_o_proj_nz, decode_tp_output_post, retire_prefill_signals
from qkv_proj_rope import decode_qkv_proj_rope

D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
LOCAL_H = M.num_attention_heads // TP_SIZE
LOCAL_O_GROUPS = M.o_groups // TP_SIZE
LOCAL_O_WIDTH = LOCAL_O_GROUPS * M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * HEAD_DIM // M.o_groups
O_LORA = M.o_lora_rank
MOE_INTER = M.moe_intermediate_size
N_LAYERS = S.layers
N_EXPERTS = S.experts
N_LOCAL_EXPERTS = S.local_experts
TOPK = S.top_k
# Keep the local gate tensors at the target model's static route width.  The
# drafter still dispatches only ``TOPK`` valid choices; the extra columns let
# PyPTO share the gate specialization with the target's six-choice route.
GATE_TOPK = 8
VOCAB = M.vocab_size
VOCAB_PER_TP = VOCAB // TP_SIZE
CAPACITY = 16
DECODE_CAPACITY = CAPACITY
MOE_TOKENS = CAPACITY
CACHE_ROWS = S.context_pages * 128
ROUTED_RECV_ROWS = EP_SIZE * MOE_TOKENS * TOPK + N_LOCAL_EXPERTS * 16
AUX_WIDTH = 8
SIGNAL_PAD = 128


@pl.jit.inline(auto_scope=False)
def draft_sublayer(
    x_hc: pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    incoming_pre_mix: pl.Tensor[[LOCAL_T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND],
    wkv: pl.Tensor[[D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, S.attention_indices], pl.INT32],
    window_cache: pl.Tensor[[CACHE_ROWS, HEAD_DIM], pl.BF16],
    attention_output: pl.Tensor[[LOCAL_T_DYN, ATTN_PARTIAL_WIDTH], pl.BF16],
    attention_hidden: pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    attention_pre_mix: pl.Tensor[[LOCAL_T_DYN, HC_MULT], pl.FP32],
    ffn_input: pl.Tensor[[LOCAL_T_DYN, D], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    output_window: pld.DistributedTensor,
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
):
    """Run one SWA attention sublayer and emit the staggered mix for the next sublayer."""
    tokens = pl.tensor.dim(x_hc, 0)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    proj_payload, proj_scales, _ = hc_head_norm_qkv_decode(
        x_hc, incoming_pre_mix, attn_norm_weight, x_norm, wq_a_scale, num_tokens, zero_padding=True,
    )
    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    q = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    decode_qkv_proj_rope(
        proj_payload, proj_scales,
        wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
        wkv, wkv_scale, kv_norm_weight,
        rope_cos, rope_sin, qr, q, kv, num_tokens,
    )
    attended = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    draft_attention(q, kv, window_slots, window_indices, attn_sink, window_cache, attended, num_tokens)
    hc_decode_mixes(
        x_hc, hc_attn_fn, hc_attn_scale, hc_attn_base,
        attention_pre_mix, post_mix, residual_mix,
        num_tokens,
    )
    if num_tokens > 0:
        decode_o_proj_nz(
            attended, wo_a, wo_b, rope_cos, rope_sin, attention_output, num_tokens,
        )
    decode_tp_output_post(
        attention_output, output_window, output_arrived, group_base, tp_rank, num_tokens, attention_epoch,
        x_hc, post_mix, residual_mix, attention_pre_mix, attention_hidden, ffn_input, False,
    )
    return attention_hidden, attention_pre_mix


@pl.jit(auto_scope=False)
def l2_drafter(
    hc_attn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    q_norm_weight: pl.Tensor[[N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wkv: pl.Tensor[[N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    kv_norm_weight: pl.Tensor[[N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    token_rope_cos: pl.Tensor[[DECODE_CAPACITY, ROPE_DIM // 2], pl.FP32],
    token_rope_sin: pl.Tensor[[DECODE_CAPACITY, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[CAPACITY], pl.INT64],
    window_indices: pl.Tensor[[CAPACITY, S.attention_indices], pl.INT32],
    hc_ffn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8],
    routed_w2: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8],
    routed_w3: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8],
    shared_w13: pl.Tensor[[N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w2: pl.Tensor[[N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    recv_meta: pld.DistributedTensor[[EP_SIZE, N_LOCAL_EXPERTS], pl.INT32],
    recv_x: pld.DistributedTensor[[ROUTED_RECV_ROWS, D], pl.INT8],
    recv_weights: pld.DistributedTensor[[ROUTED_RECV_ROWS, AUX_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor[[EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32],
    routed_output: pld.DistributedTensor[[MOE_TOKENS * TOPK, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[N_LAYERS * 1, Q_LORA], pl.FP32],
    wq_b_scale: pl.Tensor[[N_LAYERS * 1, LOCAL_H * HEAD_DIM], pl.FP32],
    wkv_scale: pl.Tensor[[N_LAYERS * 1, HEAD_DIM], pl.FP32],
    routed_w1_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * 1), MOE_INTER], pl.FP32],
    routed_w2_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * 1), D], pl.FP32],
    routed_w3_scale: pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * 1), MOE_INTER], pl.FP32],
    shared_w1_scale: pl.Tensor[[N_LAYERS * 1, MOE_INTER], pl.FP32],
    shared_w2_scale: pl.Tensor[[N_LAYERS * 1, D], pl.FP32],
    shared_w3_scale: pl.Tensor[[N_LAYERS * 1, MOE_INTER], pl.FP32],
    output_window: pld.DistributedTensor[[DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    ffn_window: pld.DistributedTensor[[DECODE_CAPACITY, D], pl.BF16],
    ffn_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    x_hc: pl.InOut[pl.Tensor[[CAPACITY, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[CAPACITY, HC_MULT], pl.FP32]],
    draft_cache: pl.InOut[pl.Tensor[[N_LAYERS, CACHE_ROWS, HEAD_DIM], pl.BF16]],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    draft_hidden: pl.Out[pl.Tensor[[CAPACITY, D], pl.BF16]],
):
    tokens = CAPACITY
    attention_count = pl.read(attention_num_tokens, [rank])
    local_moe_tokens = pl.read(moe_num_tokens, [rank])
    source_mask = pl.cast(0, pl.INDEX)
    for peer in pl.range(EP_SIZE):
        source = EP_SIZE - 1 - peer
        active_source = pl.cast(pl.read(moe_num_tokens, [source]) > source % TP_SIZE, pl.INDEX)
        source_mask = source_mask * 2 + active_source
    local_gate_inputs = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    local_gate_indices = pl.create_tensor([MOE_TOKENS, GATE_TOPK], dtype=pl.INT32)
    local_gate_weights = pl.create_tensor([MOE_TOKENS, GATE_TOPK], dtype=pl.FP32)
    attention_hidden = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
    attention_pre_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    attention_output = pl.create_tensor([tokens, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    ffn_input = pl.create_tensor([tokens, D], dtype=pl.BF16)
    ffn_owned = pl.create_tensor([tokens, D], dtype=pl.BF16)
    ffn_post = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    ffn_residual = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    x_mixed = pl.create_tensor([tokens, D], dtype=pl.BF16)
    for layer in pl.range(N_LAYERS):
        with pl.scope():
            layer_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0])
            layer_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [layer * 3])
            layer_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_attn_base, [MIX_HC], [layer * MIX_HC])
            layer_norm_weight: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_weight, [D], [layer * D])
            layer_wq_a: pl.Tensor[[D, Q_LORA], QA_KV_DTYPE, pl.NZ] = wq_a[layer]
            layer_wq_a_scale: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND] = pl.slice(wq_a_scale, [1, Q_LORA], [layer * (1), 0])
            layer_q_norm: pl.Tensor[[Q_LORA], pl.BF16] = pl.slice(q_norm_weight, [Q_LORA], [layer * Q_LORA])
            layer_wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ] = wq_b[layer]
            layer_wq_b_scale: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND] = pl.slice(wq_b_scale, [1, LOCAL_H * HEAD_DIM], [layer * (1), 0])
            layer_wkv: pl.Tensor[[D, HEAD_DIM], QA_KV_DTYPE, pl.NZ] = wkv[layer]
            layer_wkv_scale: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND] = pl.slice(wkv_scale, [1, HEAD_DIM], [layer * (1), 0])
            layer_kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(kv_norm_weight, [HEAD_DIM], [layer * HEAD_DIM])
            layer_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(attn_sink, [LOCAL_H], [layer * LOCAL_H])
            layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ] = pl.slice(wo_a, [LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], [layer * LOCAL_O_GROUPS, 0, 0])
            layer_wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.BF16, pl.NZ] = wo_b[layer]
            draft_sublayer(
                x_hc, pre_mix, layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight,
                layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink, layer_wo_a, layer_wo_b,
                token_rope_cos, token_rope_sin, window_slots, window_indices, draft_cache[layer],
                attention_output, attention_hidden, attention_pre_mix, ffn_input, attention_count,
                output_window, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, layer + 1,
            )
            ffn_routed_base = layer * N_LOCAL_EXPERTS
            ffn_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0])
            ffn_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [layer * 3])
            ffn_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_ffn_base, [MIX_HC], [layer * MIX_HC])
            layer_ffn_norm: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_weight, [D], [layer * D])
            ffn_gate_weight: pl.Tensor[[N_EXPERTS, D], pl.FP32] = pl.slice(gate_weight, [N_EXPERTS, D], [layer * N_EXPERTS, 0])
            ffn_correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32] = pl.slice(correction_bias, [N_EXPERTS], [layer * N_EXPERTS])
            ffn_routed_w1: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8] = pl.slice(routed_w1, [N_LOCAL_EXPERTS, MOE_INTER, D], [ffn_routed_base, 0, 0])
            ffn_routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * (1), MOE_INTER], pl.FP32, pl.ND] = pl.slice(routed_w1_scale, [N_LOCAL_EXPERTS * (1), MOE_INTER], [layer * (N_LOCAL_EXPERTS * (1)), 0])
            ffn_routed_w2: pl.Tensor[[N_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8] = pl.slice(routed_w2, [N_LOCAL_EXPERTS, D, MOE_INTER], [ffn_routed_base, 0, 0])
            ffn_routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * (1), D], pl.FP32, pl.ND] = pl.slice(routed_w2_scale, [N_LOCAL_EXPERTS * (1), D], [layer * (N_LOCAL_EXPERTS * (1)), 0])
            ffn_routed_w3: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8] = pl.slice(routed_w3, [N_LOCAL_EXPERTS, MOE_INTER, D], [ffn_routed_base, 0, 0])
            ffn_routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * (1), MOE_INTER], pl.FP32, pl.ND] = pl.slice(routed_w3_scale, [N_LOCAL_EXPERTS * (1), MOE_INTER], [layer * (N_LOCAL_EXPERTS * (1)), 0])
            ffn_shared_w13: pl.Tensor[[D, 2 * MOE_INTER], pl.INT8, pl.NZ] = shared_w13[layer]
            ffn_shared_w1_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND] = pl.slice(shared_w1_scale, [1, MOE_INTER], [layer * (1), 0])
            ffn_shared_w2: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ] = shared_w2[layer]
            ffn_shared_w2_scale: pl.Tensor[[1, D], pl.FP32, pl.ND] = pl.slice(shared_w2_scale, [1, D], [layer * (1), 0])
            ffn_shared_w3_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND] = pl.slice(shared_w3_scale, [1, MOE_INTER], [layer * (1), 0])
            ffn_reuse_deps = pl.array.create(1, pl.TASK_ID)
            route_payload = pl.create_tensor([MOE_TOKENS, D], dtype=pl.INT8)
            route_scales = pl.create_tensor([1, MOE_TOKENS], dtype=pl.FP32)
            moe_sublayer(
                attention_hidden, attention_pre_mix, ffn_hc_fn, ffn_hc_scale, ffn_hc_base,
                layer_ffn_norm, ffn_gate_weight, ffn_correction_bias,
                ffn_routed_w1, ffn_routed_w1_scale, ffn_routed_w2, ffn_routed_w2_scale,
                ffn_routed_w3, ffn_routed_w3_scale,
                ffn_shared_w13, ffn_shared_w1_scale, ffn_shared_w2, ffn_shared_w2_scale,
                ffn_shared_w3_scale,
                recv_meta, recv_x, recv_weights, arrived, data_arrived,
                routed_output, combine_arrived, ffn_input, ffn_owned, pre_mix, ffn_post, ffn_residual,
                local_gate_inputs, local_gate_indices, local_gate_weights,
                local_moe_tokens, rank, rank % TP_SIZE, layer + 1, ffn_reuse_deps, ffn_reuse_deps,
                False, False, MOE_TOKENS, route_payload, route_scales, source_mask,
                False, False, pl.const(0, pl.INDEX), local_experts=N_LOCAL_EXPERTS, top_k=TOPK,
            )
            prefill_ffn_restore(
                attention_hidden, ffn_owned, ffn_post, ffn_residual,
                ffn_window, ffn_arrived, x_mixed, x_hc,
                rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, local_moe_tokens, layer + 1,
                prefill=False, local_b4=False,
            )
    clear_moe_signals(x_hc, arrived, data_arrived, combine_arrived, (0, 0, 0), False)
    retire_prefill_signals(x_hc, output_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    retire_prefill_signals(x_hc, ffn_arrived, rank // TP_SIZE * TP_SIZE, rank % TP_SIZE)
    hc_head(x_hc, pre_mix, draft_hidden)
    normalized = pl.create_tensor([CAPACITY, D], dtype=pl.BF16)
    _final_norm(draft_hidden, final_norm_weight, normalized)
    lm_head_with_sampling(normalized, lm_head_weight, logit_row_indices, logits, sampled_ids,
                          hidden_window, hidden_done, logits_window, logits_done,
                          rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, 1, 1)
    return None


@pl.jit.host
def l3_drafter(
    hc_attn_fn: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * 3], pl.FP32]],
    hc_attn_base: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32]],
    attn_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * D], pl.BF16]],
    wq_a: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ]],
    q_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * Q_LORA], pl.BF16]],
    wq_b: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ]],
    wkv: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ]],
    kv_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * LOCAL_H], pl.FP32]],
    wo_a: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ]],
    wo_b: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ]],
    token_rope_cos: pl.Tensor[[EP_SIZE, DECODE_CAPACITY, ROPE_DIM // 2], pl.FP32],
    token_rope_sin: pl.Tensor[[EP_SIZE, DECODE_CAPACITY, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[EP_SIZE, CAPACITY], pl.INT64],
    window_indices: pl.Tensor[[EP_SIZE, CAPACITY, S.attention_indices], pl.INT32],
    hc_ffn_fn: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * 3], pl.FP32]],
    hc_ffn_base: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32]],
    ffn_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * D], pl.BF16]],
    gate_weight: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * N_EXPERTS, D], pl.FP32]],
    correction_bias: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * N_EXPERTS], pl.FP32]],
    routed_w1: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8]],
    routed_w2: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8]],
    routed_w3: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8]],
    shared_w13: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ]],
    shared_w2: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ]],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    wq_a_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * 1, Q_LORA], pl.FP32]],
    wq_b_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * 1, LOCAL_H * HEAD_DIM], pl.FP32]],
    wkv_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * 1, HEAD_DIM], pl.FP32]],
    routed_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * 1), MOE_INTER], pl.FP32]],
    routed_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * 1), D], pl.FP32]],
    routed_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * (N_LOCAL_EXPERTS * 1), MOE_INTER], pl.FP32]],
    shared_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * 1, MOE_INTER], pl.FP32]],
    shared_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * 1, D], pl.FP32]],
    shared_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * 1, MOE_INTER], pl.FP32]],
    final_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    lm_head_weight: pl.Array[EP_SIZE, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    logit_row_indices: pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    x_hc: pl.InOut[pl.Tensor[[EP_SIZE, CAPACITY, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[EP_SIZE, CAPACITY, HC_MULT], pl.FP32]],
    draft_cache: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, CACHE_ROWS, HEAD_DIM], pl.BF16]]],
    logits: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]]],
    sampled_ids: pl.Out[pl.Tensor[[EP_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    draft_hidden: pl.Out[pl.Array[EP_SIZE, pl.Tensor[[CAPACITY, D], pl.BF16]]],
    execute_layers: pl.Scalar[pl.INT32] = 1,
):
    recv_meta_buffer = pld.alloc_window_buffer([EP_SIZE, N_LOCAL_EXPERTS], dtype=pl.INT32)
    recv_x_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, D], dtype=pl.INT8)
    recv_weights_buffer = pld.alloc_window_buffer([ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
    arrived_buffer = pld.alloc_window_buffer([EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
    data_arrived_buffer = pld.alloc_window_buffer([EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32)
    routed_output_buffer = pld.alloc_window_buffer([MOE_TOKENS * TOPK, D], dtype=pl.BF16)
    combine_arrived_buffer = pld.alloc_window_buffer([EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32)
    output_window_buffer = pld.alloc_window_buffer([DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    output_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    ffn_window_buffer = pld.alloc_window_buffer([DECODE_CAPACITY, D], dtype=pl.BF16)
    ffn_arrived_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    hidden_window_buffer = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    hidden_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    logits_window_buffer = pld.alloc_window_buffer([MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
    logits_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        recv_meta = pld.window(recv_meta_buffer, [EP_SIZE, N_LOCAL_EXPERTS], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buffer, [ROUTED_RECV_ROWS, D], dtype=pl.INT8)
        recv_weights = pld.window(recv_weights_buffer, [ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
        arrived = pld.window(arrived_buffer, [EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
        data_arrived = pld.window(data_arrived_buffer, [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32)
        routed_output = pld.window(routed_output_buffer, [MOE_TOKENS * TOPK, D], dtype=pl.BF16)
        combine_arrived = pld.window(combine_arrived_buffer, [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32)
        output_window = pld.window(output_window_buffer, [DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        output_arrived = pld.window(output_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        ffn_window = pld.window(ffn_window_buffer, [DECODE_CAPACITY, D], dtype=pl.BF16)
        ffn_arrived = pld.window(ffn_arrived_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        hidden_window = pld.window(hidden_window_buffer, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        hidden_done = pld.window(hidden_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        logits_window = pld.window(logits_window_buffer, [MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
        logits_done = pld.window(logits_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
        if execute_layers != 0:
            l2_drafter(
                hc_attn_fn[rank],
                hc_attn_scale[rank],
                hc_attn_base[rank],
                attn_norm_weight[rank],
                wq_a[rank],
                q_norm_weight[rank],
                wq_b[rank],
                wkv[rank],
                kv_norm_weight[rank],
                attn_sink[rank],
                wo_a[rank],
                wo_b[rank],
                token_rope_cos[rank],
                token_rope_sin[rank],
                window_slots[rank],
                window_indices[rank],
                hc_ffn_fn[rank],
                hc_ffn_scale[rank],
                hc_ffn_base[rank],
                ffn_norm_weight[rank],
                gate_weight[rank],
                correction_bias[rank],
                routed_w1[rank],
                routed_w2[rank],
                routed_w3[rank],
                shared_w13[rank],
                shared_w2[rank],
                recv_meta,
                recv_x,
                recv_weights,
                arrived,
                data_arrived,
                routed_output,
                combine_arrived,
                moe_num_tokens,
                attention_num_tokens,
                rank,
                wq_a_scale[rank],
                wq_b_scale[rank],
                wkv_scale[rank],
                routed_w1_scale[rank],
                routed_w2_scale[rank],
                routed_w3_scale[rank],
                shared_w1_scale[rank],
                shared_w2_scale[rank],
                shared_w3_scale[rank],
                output_window,
                output_arrived,
                ffn_window,
                ffn_arrived,
                final_norm_weight[rank],
                lm_head_weight[rank],
                logit_row_indices[rank],
                hidden_window,
                hidden_done,
                logits_window,
                logits_done,
                x_hc[rank],
                pre_mix[rank],
                draft_cache[rank],
                logits[rank],
                sampled_ids[rank],
                draft_hidden[rank],
                device=rank,
            )
    return None


def validate_drafter(devices, *, sim=False):
    """Dispatch all EP peers with five rows on the first TP group."""
    import inspect

    import torch
    from golden import ScalarSpec, TensorSpec, run
    from pypto.ir import DistributedConfig
    from hc import golden_hc_collapse, golden_hc_post, golden_mhc_mixes
    from rmsnorm import golden_rms_norm_tiled

    rows = S.query_rows
    counts = torch.zeros(EP_SIZE, dtype=torch.int32)
    counts[:TP_SIZE] = rows
    row_ids = torch.full((EP_SIZE, MAX_LOGIT_ROWS), -1, dtype=torch.int32)
    row_ids[0, :rows] = torch.arange(rows)
    source = torch.zeros(EP_SIZE, CAPACITY, HC_MULT, D)
    # Each query has a distinct channel and stream. The rotary, attention and
    # expert weights are zero so the final output is the six residual mixes.
    for row in range(rows):
        source[:TP_SIZE, row, row % HC_MULT, row] = row + 1
    base = torch.zeros(N_LAYERS, MIX_HC)
    base[:, :HC_MULT] = torch.linspace(-3, 3, HC_MULT)
    base[:, 2 * HC_MULT:] = 8 * torch.eye(HC_MULT).roll(1, dims=0).flatten()
    base = base.flatten().expand(EP_SIZE, -1).contiguous()
    values = dict(x_hc=source, attention_num_tokens=counts, moe_num_tokens=counts, logit_row_indices=row_ids,
                  hc_attn_base=base, hc_ffn_base=base, final_norm_weight=1, window_slots=-1, window_indices=-1)

    def head():
        shards = torch.zeros(EP_SIZE, VOCAB_PER_TP, D, dtype=torch.bfloat16)
        for row in range(rows):
            shards[row % TP_SIZE::TP_SIZE, row + 1, row] = 1
        return shards

    values["lm_head_weight"] = head
    dtypes = {pl.INT32: torch.int32, pl.INT8: torch.int8, pl.INT64: torch.int64,
              pl.FP32: torch.float32, pl.BF16: torch.bfloat16}
    specs = []
    for name, param in inspect.signature(l3_drafter._func).parameters.items():
        if name == "execute_layers":
            specs.append(ScalarSpec(name, torch.int32, 1, compile_runtime=True))
            continue
        annotation = getattr(param.annotation, "inner", param.annotation)
        stacked = isinstance(annotation, pl.Array)
        tensor = annotation.dtype if stacked else annotation
        shape = [annotation.extent, *tensor.shape] if stacked else list(tensor.shape)
        if name in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "shared_w13", "shared_w2"):
            ranks, matrices, k, n = shape
            block = 16 if tensor.dtype == pl.BF16 else 32
            shape = [ranks, matrices, n // block, k // 16, 16, block]
        specs.append(TensorSpec(name, shape, dtypes[tensor.dtype], init_value=values.get(name, 0)))

    def golden(tensors):
        hidden = source[0, :rows].clone()
        zero = torch.zeros(rows, D)
        for layer in range(N_LAYERS):
            for phase in ("attn", "ffn"):
                weights = tensors[f"hc_{phase}_fn"][0].reshape(N_LAYERS, MIX_HC, HC_DIM)[layer]
                scale = tensors[f"hc_{phase}_scale"][0].reshape(N_LAYERS, 3)[layer]
                bias = tensors[f"hc_{phase}_base"][0].reshape(N_LAYERS, MIX_HC)[layer]
                pre, post, mix = golden_mhc_mixes(hidden, weights, scale, bias)
                hidden = golden_hc_post(zero, hidden, post, mix)
        collapsed = golden_hc_collapse(hidden, pre).bfloat16()
        tensors["x_hc"][:TP_SIZE, :rows] = hidden
        tensors["pre_mix"][:TP_SIZE, :rows] = pre
        tensors["draft_hidden"][:TP_SIZE, :rows] = collapsed
        normalized = golden_rms_norm_tiled(collapsed, tensors["final_norm_weight"][0])
        tensors["logits"].zero_()
        for row in range(rows):
            token = (row % TP_SIZE) * VOCAB_PER_TP + row + 1
            tensors["logits"][0, :rows, token] = normalized[:, row].float()
        tensors["sampled_ids"].zero_()
        tensors["sampled_ids"][:, :, 0] = tensors["logits"].argmax(-1).int()

    def active_rows(actual, expected, **kwargs):
        actual, expected = actual[:TP_SIZE, :rows], expected[:TP_SIZE, :rows]
        return torch.allclose(actual.float(), expected.float(), atol=1e-4, rtol=0.01), "active drafter rows"

    def exact_ids(actual, expected, **kwargs):
        return torch.equal(actual, expected), "sampled token IDs"

    comparisons = {name: active_rows for name in ("x_hc", "pre_mix", "draft_hidden")}
    comparisons["sampled_ids"] = exact_ids
    result = run(l3_drafter, specs, golden_fn=golden, rtol=0.01, atol=1e-4, compare_fn=comparisons,
                 config=dict(backend_type="a2a3", execution_mode=sim,
                             distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0)))
    if not result.passed:
        raise RuntimeError(result.error)
