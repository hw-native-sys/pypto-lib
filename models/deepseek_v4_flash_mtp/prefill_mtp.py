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
"""DeepSeek-V4 MTP prefill: projection, SWA attention, MoE, HC head, RMSNorm, and LM head."""

import argparse

import pypto.language as pl
import pypto.language.distributed as pld
from golden import ratio_allclose, ratio_reldiff, run
from pypto.ir import DistributedConfig


from config import FLASH as M, PREFILL_TOKENS
from prefill_cp_zigzag import PREFILL_HOST_PLAN
from hc_head import (
    EPS as HC_HEAD_RMS_EPS,
    HC_DIM_INV as HC_HEAD_DIM_INV,
    HC_EPS as HC_HEAD_EPS,
    LINEAR_K_TILE as HC_HEAD_LINEAR_K_TILE,
    RMS_K_TILE as HC_HEAD_RMS_K_TILE,
    hc_head,
)
from lm_head import (
    GROUP_LOGIT_ROWS,
    MAX_LOGIT_ROWS,
    TP_SIZE as LM_HEAD_TP_SIZE,
    VOCAB as LM_HEAD_VOCAB,
    VOCAB_PER_TP,
    golden_lm_head,
    l2_lm_head,
)
from prefill_moe import (
    PREFILL_MOE_EXPERT_SCALE_PAD,
    PrefillMoELayout,
    make_prefill_moe,
    clear_prefill_moe_signals,
    PREFILL_MOE_SCALE_PAD,
    D,
    HC_DIM,
    HC_MULT,
    MIX_HC,
    MOE_INTER,
    N_EXPERTS_GLOBAL,
    N_LOCAL,
    N_RANKS,
    TOPK,
    VOCAB,
    build_tensor_specs as build_moe_tensor_specs,
    golden_prefill_moe,
)
from mtp_projection import _quantize_weight_per_out, golden_mtp_projection, mtp_projection
from prefill_swa import (
    BLOCK_NUM,
    BLOCK_TABLE_BLOCKS,
    BLOCK_NUM_DYN,
    BLOCK_SIZE,
    H,
    HEAD_DIM,
    MAX_SEQ_LEN,
    O_GROUP_IN,
    O_GROUPS,
    O_LORA,
    Q_LORA,
    ROPE_HEAD_DIM,
    golden_prefill_attention_swa,
    prefill_mtp_attention_swa,
    build_tensor_specs as build_swa_tensor_specs,
)
from rmsnorm import golden_rms_norm, rms_norm


# model config
T = PREFILL_TOKENS
PREFILL_MOE_LAYOUT = PrefillMoELayout(T)
prefill_moe = make_prefill_moe(PREFILL_MOE_LAYOUT)
PREFILL_MOE_ROUTES_PER_SRC = PREFILL_MOE_LAYOUT.routes_per_source
PREFILL_MOE_TOTAL_CAP = PREFILL_MOE_LAYOUT.total_capacity
PREFILL_MOE_GROUPED_TOTAL_CAP = PREFILL_MOE_LAYOUT.grouped_capacity
PREFILL_MOE_GROUP_WORK_ROWS = PREFILL_MOE_GROUPED_TOTAL_CAP if PREFILL_HOST_PLAN else 1
MTP_LAYER_ID = M.num_hidden_layers

# communication
MTP_MOE_EPOCH = 1

# Static parameters to keep device-resident, sharded per MTP rank.  Every tensor
# is laid out as ``[N_RANKS, *tail]`` and consumed as ``weight[r]`` on
# ``device=r``, so ``resident="stacked"`` uploads shard ``r`` once to that card
# and reuses it across validation, warmup, and timed rounds.  Dynamic activations,
# request ids, and block/slot metadata deliberately remain per-call.
# ``lm_head_weight`` is constructed separately below and is resident as well.
RESIDENT_WEIGHT_NAMES = frozenset({
    # MTP projection.
    "enorm_w", "hnorm_w",
    "e_proj_w", "e_proj_w_scale", "e_proj_smooth",
    "h_proj_w", "h_proj_w_scale", "h_proj_smooth",
    # SWA attention and RoPE constants.
    "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_w",
    "wq_a", "wq_b", "wq_b_scale", "wkv", "gamma_cq", "gamma_ckv",
    "freqs_cos", "freqs_sin", "attn_sink", "wo_a", "wo_b", "wo_b_scale",
    # MoE weights and the static token-to-expert lookup table.
    "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "norm_w",
    "gate_w", "gate_bias", "tid2eid",
    "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale",
    "routed_w2", "routed_w2_scale",
    "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale",
    "shared_w2", "shared_w2_scale",
    # MTP HC head and final norm.
    "mtp_hc_head_fn", "mtp_hc_head_scale", "mtp_hc_head_base", "mtp_norm_w",
})


@pl.jit(auto_scope=False)
def mtp_prefill_fwd(
    hidden_states: pl.Tensor[[T, D], pl.BF16],
    prev_hidden_states: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    enorm_w: pl.Tensor[[D], pl.FP32],
    hnorm_w: pl.Tensor[[D], pl.FP32],
    e_proj_w: pl.Tensor[[D, D], pl.INT8, pl.NZ],
    e_proj_w_scale: pl.Tensor[[D], pl.FP32],
    e_proj_smooth: pl.Tensor[[D], pl.FP32],
    h_proj_w: pl.Tensor[[D, D], pl.INT8, pl.NZ],
    h_proj_w_scale: pl.Tensor[[D], pl.FP32],
    h_proj_smooth: pl.Tensor[[D], pl.FP32],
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
    freqs_cos: pl.Tensor[[2, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[2, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    ori_block_table: pl.Tensor[[BLOCK_TABLE_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8, pl.NZ],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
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
    mtp_hc_head_fn: pl.Tensor[[HC_MULT, HC_DIM], pl.FP32],
    mtp_hc_head_scale: pl.Tensor[[1], pl.FP32],
    mtp_hc_head_base: pl.Tensor[[HC_MULT], pl.FP32],
    mtp_norm_w: pl.Tensor[[D], pl.BF16],
    count_target: pld.DistributedTensor[[N_RANKS, N_LOCAL], pl.INT32],
    count_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    x_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    x_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    scale_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    hidden_out: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    pre_hc_hidden_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
) -> None:
    nt: pl.Scalar[pl.INT32] = num_tokens
    swa_cos_profile: pl.Tensor[[1, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16] = pl.slice(
        freqs_cos, [1, MAX_SEQ_LEN, ROPE_HEAD_DIM], [0, 0, 0]
    )
    swa_sin_profile: pl.Tensor[[1, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16] = pl.slice(
        freqs_sin, [1, MAX_SEQ_LEN, ROPE_HEAD_DIM], [0, 0, 0]
    )
    swa_freqs_cos: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16] = pl.reshape(
        swa_cos_profile, [MAX_SEQ_LEN, ROPE_HEAD_DIM]
    )
    swa_freqs_sin: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16] = pl.reshape(
        swa_sin_profile, [MAX_SEQ_LEN, ROPE_HEAD_DIM]
    )
    projected = pl.create_tensor([T, HC_MULT, D], dtype=pl.FP32)
    with pl.scope():
        mtp_projection(
            hidden_states, prev_hidden_states,
            enorm_w, hnorm_w,
            e_proj_w, e_proj_w_scale, e_proj_smooth,
            h_proj_w, h_proj_w_scale, h_proj_smooth,
            projected,
        )

    x_attn = pl.create_tensor([T, HC_MULT, D], dtype=pl.FP32)
    with pl.scope():
        prefill_mtp_attention_swa(
            projected,
            hc_attn_fn, hc_attn_scale, hc_attn_base,
            attn_norm_w,
            wq_a, wq_b, wq_b_scale,
            wkv, gamma_cq, gamma_ckv,
            swa_freqs_cos, swa_freqs_sin,
            ori_block_table, ori_slot_mapping,
            position_ids,
            attn_sink, wo_a, wo_b, wo_b_scale,
            kv_cache,
            x_attn, nt,
        )

    moe_x_mixed = pl.create_tensor([T, D], dtype=pl.BF16)
    moe_post_ffn = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
    moe_comb_ffn = pl.create_tensor([T, HC_MULT * HC_MULT], dtype=pl.FP32)
    moe_ffn_out = pl.create_tensor([T, D], dtype=pl.BF16)
    moe_grouped_x = pl.create_tensor([PREFILL_MOE_GROUP_WORK_ROWS, D], dtype=pl.INT8)
    moe_grouped_scale = pl.create_tensor([PREFILL_MOE_GROUP_WORK_ROWS, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32)
    moe_grouped_y = pl.create_tensor([PREFILL_MOE_GROUP_WORK_ROWS, D], dtype=pl.BF16)
    completion = pl.create_tensor([1, 1, 8], dtype=pl.FP32)
    with pl.scope():
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mtp_prefill_attention_ready", allow_early_resolve=False) as attention_ready:
            _attention_ready = pl.read(x_attn, [0, 0, 0])
        moe_tid = prefill_moe(
            x_attn, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
            norm_w, gate_w, gate_bias, tid2eid, input_ids,
            routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
            routed_w2, routed_w2_scale,
            shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
            shared_w2, shared_w2_scale, pre_hc_hidden_out,
            moe_x_mixed, moe_post_ffn, moe_comb_ffn, moe_ffn_out,
            moe_grouped_x, moe_grouped_scale, moe_grouped_y,
            count_target, count_signal, x_target, x_signal,
            scale_target, reverse_target, reverse_signal,
            attention_ready, pl.cast(MTP_LAYER_ID, pl.INT32),
            pl.cast(MTP_MOE_EPOCH, pl.INT32), nt, nt * N_RANKS,
        )

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mtp_prefill_moe_complete",
                   deps=[moe_tid], allow_early_resolve=False):
            completion[0:1, 0:1, 0:8] = pl.slice(pre_hc_hidden_out, [1, 1, 8], [0, 0, 0])
    clear_prefill_moe_signals(completion, count_signal, x_signal, reverse_signal)
    x_head = pl.create_tensor([T, D], dtype=pl.BF16)
    with pl.scope():
        hc_head(pre_hc_hidden_out, mtp_hc_head_fn, mtp_hc_head_scale, mtp_hc_head_base, x_head)
        rms_norm(x_head, mtp_norm_w, hidden_out)


@pl.jit.host
def l3_mtp_prefill_fwd(
    hidden_states: pl.Tensor[[N_RANKS, T, D], pl.BF16],
    prev_hidden_states: pl.Tensor[[N_RANKS, T, HC_MULT, D], pl.FP32],
    enorm_w: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
    hnorm_w: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
    e_proj_w: pl.Array[N_RANKS, pl.Tensor[[D, D], pl.INT8]],
    e_proj_w_scale: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
    e_proj_smooth: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
    h_proj_w: pl.Array[N_RANKS, pl.Tensor[[D, D], pl.INT8]],
    h_proj_w_scale: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
    h_proj_smooth: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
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
    freqs_cos: pl.Array[N_RANKS, pl.Tensor[[2, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16]],
    freqs_sin: pl.Array[N_RANKS, pl.Tensor[[2, MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16]],
    ori_block_table: pl.Tensor[[N_RANKS, BLOCK_TABLE_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[N_RANKS, T], pl.INT64],
    position_ids: pl.Tensor[[N_RANKS, T], pl.INT32],
    attn_sink: pl.Array[N_RANKS, pl.Tensor[[H], pl.FP32]],
    wo_a: pl.Array[N_RANKS, pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16]],
    wo_b: pl.Array[N_RANKS, pl.Tensor[[O_GROUPS, D, O_LORA], pl.INT8]],
    wo_b_scale: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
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
    mtp_hc_head_fn: pl.Array[N_RANKS, pl.Tensor[[HC_MULT, HC_DIM], pl.FP32]],
    mtp_hc_head_scale: pl.Array[N_RANKS, pl.Tensor[[1], pl.FP32]],
    mtp_hc_head_base: pl.Array[N_RANKS, pl.Tensor[[HC_MULT], pl.FP32]],
    mtp_norm_w: pl.Array[N_RANKS, pl.Tensor[[D], pl.BF16]],
    lm_head_weight: pl.Array[N_RANKS, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    logit_row_indices: pl.Tensor[[N_RANKS, MAX_LOGIT_ROWS], pl.INT32],
    kv_cache: pl.InOut[pl.Array[N_RANKS, pl.Tensor[[BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]]],
    hidden_out: pl.Out[pl.Array[N_RANKS, pl.Tensor[[T, D], pl.BF16]]],
    pre_hc_hidden_out: pl.Out[pl.Array[N_RANKS, pl.Tensor[[T, HC_MULT, D], pl.FP32]]],
    logits: pl.Out[pl.Array[N_RANKS, pl.Tensor[[MAX_LOGIT_ROWS, LM_HEAD_VOCAB], pl.FP32]]],
    num_tokens: pl.Scalar[pl.INT32],
):
    count_target_buf = pld.alloc_window_buffer([N_RANKS, N_LOCAL], dtype=pl.INT32)
    count_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    x_target_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, D], dtype=pl.INT8)
    x_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    scale_target_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], dtype=pl.FP32)
    reverse_target_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, D], dtype=pl.BF16)
    reverse_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)

    for r in pl.range(pld.world_size()):
        count_target = pld.window(count_target_buf, [N_RANKS, N_LOCAL], dtype=pl.INT32)
        count_signal = pld.window(count_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        x_target = pld.window(x_target_buf, [PREFILL_MOE_TOTAL_CAP, D], dtype=pl.INT8)
        x_signal = pld.window(x_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        scale_target = pld.window(scale_target_buf, [PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], dtype=pl.FP32)
        reverse_target = pld.window(reverse_target_buf, [PREFILL_MOE_TOTAL_CAP, D], dtype=pl.BF16)
        reverse_signal = pld.window(reverse_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        mtp_prefill_fwd(
            hidden_states[r], prev_hidden_states[r],
            enorm_w[r], hnorm_w[r],
            e_proj_w[r], e_proj_w_scale[r], e_proj_smooth[r],
            h_proj_w[r], h_proj_w_scale[r], h_proj_smooth[r],
            hc_attn_fn[r], hc_attn_scale[r], hc_attn_base[r],
            attn_norm_w[r],
            wq_a[r], wq_b[r], wq_b_scale[r],
            wkv[r], gamma_cq[r], gamma_ckv[r],
            freqs_cos[r], freqs_sin[r],
            ori_block_table[r], ori_slot_mapping[r],
            position_ids[r],
            attn_sink[r], wo_a[r], wo_b[r], wo_b_scale[r],
            hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
            norm_w[r], gate_w[r], gate_bias[r],
            tid2eid[r], input_ids[r],
            routed_w1[r], routed_w1_scale[r], routed_w3[r], routed_w3_scale[r],
            routed_w2[r], routed_w2_scale[r],
            shared_w1[r], shared_w1_scale[r], shared_w3[r], shared_w3_scale[r],
            shared_w2[r], shared_w2_scale[r],
            mtp_hc_head_fn[r], mtp_hc_head_scale[r], mtp_hc_head_base[r], mtp_norm_w[r],
            count_target, count_signal, x_target, x_signal, scale_target,
            reverse_target, reverse_signal,
            kv_cache[r],
            hidden_out[r], pre_hc_hidden_out[r],
            num_tokens,
            device=r,
        )

    lm_head_hidden_window_buf = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    lm_head_logits_window_buf = pld.alloc_window_buffer(MAX_LOGIT_ROWS * LM_HEAD_VOCAB * 4)
    lm_head_hidden_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    lm_head_logits_done_buf = pld.alloc_window_buffer([LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
    for r in pl.range(pld.world_size()):
        hidden_window = pld.window(lm_head_hidden_window_buf, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        hidden_done = pld.window(lm_head_hidden_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        logits_window = pld.window(lm_head_logits_window_buf, [MAX_LOGIT_ROWS, LM_HEAD_VOCAB], dtype=pl.FP32)
        logits_done = pld.window(lm_head_logits_done_buf, [LM_HEAD_TP_SIZE, 1], dtype=pl.INT32)
        l2_lm_head(
            hidden_out[r], lm_head_weight[r], logit_row_indices[r],
            hidden_window, hidden_done, logits_window, logits_done,
            logits[r],
            r // LM_HEAD_TP_SIZE * LM_HEAD_TP_SIZE, r % LM_HEAD_TP_SIZE,
            device=r,
        )


def _projection_specs():
    import torch
    from golden import TensorSpec
    from utils import pack_nz

    e_proj_cache = None
    h_proj_cache = None

    def init_proj_pair():
        weights = []
        scales = []
        for _ in range(N_RANKS):
            w = (torch.rand(D, D) / D ** 0.5).to(torch.bfloat16)
            w_i8, scale = _quantize_weight_per_out(w)
            weights.append(w_i8)
            scales.append(scale.float())
        return torch.stack(weights, dim=0).contiguous(), torch.stack(scales, dim=0).contiguous()

    def init_e_proj_w():
        nonlocal e_proj_cache
        e_proj_cache = init_proj_pair()
        return pack_nz(e_proj_cache[0])

    def init_e_proj_w_scale():
        nonlocal e_proj_cache
        if e_proj_cache is None:
            e_proj_cache = init_proj_pair()
        return e_proj_cache[1]

    def init_h_proj_w():
        nonlocal h_proj_cache
        h_proj_cache = init_proj_pair()
        return pack_nz(h_proj_cache[0])

    def init_h_proj_w_scale():
        nonlocal h_proj_cache
        if h_proj_cache is None:
            h_proj_cache = init_proj_pair()
        return h_proj_cache[1]

    def init_hidden_states():
        return torch.randn(N_RANKS, T, D).to(torch.bfloat16)

    def init_prev_hidden_states():
        return torch.randn(N_RANKS, T, HC_MULT, D).to(torch.bfloat16)

    def init_projection_ones():
        return torch.ones(N_RANKS, D)

    return [
        TensorSpec("hidden_states", [N_RANKS, T, D], torch.bfloat16, init_value=init_hidden_states),
        TensorSpec("prev_hidden_states", [N_RANKS, T, HC_MULT, D], torch.float32, init_value=init_prev_hidden_states),
        TensorSpec("enorm_w", [N_RANKS, D], torch.float32, init_value=init_projection_ones),
        TensorSpec("hnorm_w", [N_RANKS, D], torch.float32, init_value=init_projection_ones),
        TensorSpec("e_proj_w", [N_RANKS, D, D], torch.int8, init_value=init_e_proj_w),
        TensorSpec("e_proj_w_scale", [N_RANKS, D], torch.float32, init_value=init_e_proj_w_scale),
        TensorSpec("e_proj_smooth", [N_RANKS, D], torch.float32, init_value=init_projection_ones),
        TensorSpec("h_proj_w", [N_RANKS, D, D], torch.int8, init_value=init_h_proj_w),
        TensorSpec("h_proj_w_scale", [N_RANKS, D], torch.float32, init_value=init_h_proj_w_scale),
        TensorSpec("h_proj_smooth", [N_RANKS, D], torch.float32, init_value=init_projection_ones),
    ]


def _mtp_head_specs():
    import torch
    from golden import TensorSpec

    base = [5.9166, -3.6223, -2.9324, -3.3124]

    def init_hc_head_fn():
        return torch.randn(N_RANKS, HC_MULT, HC_DIM) * 0.0519

    def init_hc_head_scale():
        return torch.full((N_RANKS, 1), 0.076099, dtype=torch.float32)

    def init_hc_head_base():
        return torch.tensor(base, dtype=torch.float32).view(1, HC_MULT).expand(N_RANKS, -1).contiguous()

    def init_norm_w():
        return (torch.randn(N_RANKS, D) * 0.1 + 1.0).to(torch.bfloat16)

    return [
        TensorSpec("mtp_hc_head_fn", [N_RANKS, HC_MULT, HC_DIM], torch.float32, init_value=init_hc_head_fn),
        TensorSpec("mtp_hc_head_scale", [N_RANKS, 1], torch.float32, init_value=init_hc_head_scale),
        TensorSpec("mtp_hc_head_base", [N_RANKS, HC_MULT], torch.float32, init_value=init_hc_head_base),
        TensorSpec("mtp_norm_w", [N_RANKS, D], torch.bfloat16, init_value=init_norm_w),
    ]



def order_specs(entry, specs):
    """Order fixture specs to match the entry parameter order."""
    positions = {name: index for index, name in enumerate(entry.param_names)}
    return sorted(specs, key=lambda spec: positions[spec.name])


def build_tensor_specs(
    start_pos=0,
    num_tokens=T,
    ori_block_num=BLOCK_NUM,
    output_mode="validate",
):
    import torch
    from golden import ScalarSpec, TensorSpec
    from utils import pack_nz

    if output_mode not in ("validate", "device-resident"):
        raise ValueError(f"unsupported output_mode {output_mode!r}; expected 'validate' or 'device-resident'")
    # Both modes use the same resident device buffers. ``main`` controls whether
    # they are copied to host once for golden validation or remain device-only.

    # MTP consumes SWA and MoE only; no main-forward compressor fixtures are needed.
    base = {}
    for spec in build_swa_tensor_specs(start_pos=start_pos, num_tokens=num_tokens):
        if not isinstance(spec, TensorSpec) or spec.name in {"x_hc", "x_out"}:
            continue
        name = "ori_block_table" if spec.name == "block_table" else spec.name

        def init_ranked(spec=spec):
            return torch.stack([spec.create_tensor() for _ in range(N_RANKS)], dim=0).contiguous()

        base[name] = TensorSpec(name, [N_RANKS, *spec.shape], spec.dtype, init_value=init_ranked)

    # Preserve the two-profile host ABI; MTP attention consumes the raw profile.
    from utils import build_rope_tables

    compressed_rope = build_rope_tables(M, 4, dtype=torch.bfloat16)
    for name, compressed in zip(("freqs_cos", "freqs_sin"), compressed_rope):
        raw = base[name]

        def init_rope(raw=raw, compressed=compressed):
            return torch.stack((raw.create_tensor(), compressed.unsqueeze(0).expand(N_RANKS, -1, -1)), dim=1)

        base[name] = TensorSpec(name, [N_RANKS, 2, MAX_SEQ_LEN, ROPE_HEAD_DIM], raw.dtype, init_value=init_rope)

    def init_lm_head_weight():
        shards = (torch.randn(LM_HEAD_TP_SIZE, VOCAB_PER_TP, D) / D ** 0.5).to(torch.bfloat16)
        return pack_nz(torch.stack([shards[r % LM_HEAD_TP_SIZE] for r in range(N_RANKS)], dim=0))

    def init_logit_row_indices():
        indices = torch.full((N_RANKS, MAX_LOGIT_ROWS), -1, dtype=torch.int32)
        valid_rows = max(min(num_tokens, MAX_LOGIT_ROWS), 0)
        indices[:, :valid_rows] = torch.arange(valid_rows, dtype=torch.int32)
        return indices

    projection = {spec.name: spec for spec in _projection_specs()}
    mtp_head = {spec.name: spec for spec in _mtp_head_specs()}
    moe_tensor_specs = build_moe_tensor_specs(layer_id=MTP_LAYER_ID, num_tokens=num_tokens, token_capacity=T)
    moe_specs = {spec.name: spec for spec in moe_tensor_specs if isinstance(spec, TensorSpec)}

    def init_tid2eid():
        ids = torch.arange(VOCAB, dtype=torch.int64).view(VOCAB, 1)
        ks = torch.arange(TOPK, dtype=torch.int64).view(1, TOPK)
        table = ((ids * TOPK + ks) % N_EXPERTS_GLOBAL).to(torch.int32)
        return table.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_input_ids():
        rows = torch.stack([torch.roll(torch.arange(T, dtype=torch.int64), shifts=r) for r in range(N_RANKS)])
        rows[:, num_tokens:] = -1
        return rows

    moe_specs["tid2eid"].init_value = init_tid2eid
    moe_specs["input_ids"].init_value = init_input_ids

    ordered_names = [
        "hidden_states", "prev_hidden_states",
        "enorm_w", "hnorm_w",
        "e_proj_w", "e_proj_w_scale", "e_proj_smooth",
        "h_proj_w", "h_proj_w_scale", "h_proj_smooth",
        "hc_attn_fn", "hc_attn_scale", "hc_attn_base",
        "attn_norm_w",
        "wq_a", "wq_b", "wq_b_scale",
        "wkv", "gamma_cq", "gamma_ckv",
        "freqs_cos", "freqs_sin",
        "kv_cache", "ori_block_table", "ori_slot_mapping",
        "position_ids",
        "attn_sink", "wo_a", "wo_b", "wo_b_scale",
        "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base",
        "norm_w",
        "gate_w", "gate_bias", "tid2eid", "input_ids",
        "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale",
        "routed_w2", "routed_w2_scale",
        "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale",
        "shared_w2", "shared_w2_scale",
        "mtp_hc_head_fn", "mtp_hc_head_scale", "mtp_hc_head_base",
        "mtp_norm_w",
    ]

    specs = []
    for name in ordered_names:
        if name in projection:
            specs.append(projection[name])
        elif name in mtp_head:
            specs.append(mtp_head[name])
        elif name in moe_specs:
            specs.append(moe_specs[name])
        elif name == "kv_cache":
            cache_dtype = base[name].dtype

            def init_kv_cache():
                return torch.zeros(N_RANKS, ori_block_num, BLOCK_SIZE, 1, HEAD_DIM, dtype=cache_dtype)

            cache_spec = TensorSpec(
                name, [N_RANKS, ori_block_num, BLOCK_SIZE, 1, HEAD_DIM], cache_dtype,
                init_value=init_kv_cache,
                resident="stacked",
            )
            specs.append(cache_spec)
        elif name == "ori_block_table":
            table_dtype = base[name].dtype

            def init_ori_block_table():
                table = torch.arange(BLOCK_TABLE_BLOCKS, dtype=table_dtype).remainder(ori_block_num)
                return table.view(1, BLOCK_TABLE_BLOCKS).expand(N_RANKS, -1).contiguous()

            block_table_spec = TensorSpec(name, [N_RANKS, BLOCK_TABLE_BLOCKS], table_dtype, init_value=init_ori_block_table)
            specs.append(block_table_spec)
        elif name == "ori_slot_mapping":
            slot_init = base[name].init_value

            def init_ori_slot_mapping():
                slots = torch.remainder(slot_init()[:1].reshape(1, T), ori_block_num * BLOCK_SIZE)
                return slots.expand(N_RANKS, -1).contiguous()

            slot_mapping_spec = TensorSpec(name, [N_RANKS, T], base[name].dtype, init_value=init_ori_slot_mapping)
            specs.append(slot_mapping_spec)
        else:
            specs.append(base[name])

    # Keep static weights on their consuming cards.  Apply this after assembly
    # so the policy is independent of which component builder produced a spec.
    for spec in specs:
        if spec.name in RESIDENT_WEIGHT_NAMES:
            spec.resident = "stacked"

    lm_head_spec = TensorSpec(
        "lm_head_weight", [N_RANKS, VOCAB_PER_TP, D], torch.bfloat16,
        init_value=init_lm_head_weight,
        resident="stacked",
    )
    specs.append(lm_head_spec)
    hidden_out_spec = TensorSpec("hidden_out", [N_RANKS, T, D], torch.bfloat16, resident="stacked")
    specs.append(hidden_out_spec)
    pre_hc_hidden_spec = TensorSpec("pre_hc_hidden_out", [N_RANKS, T, HC_MULT, D], torch.float32, resident="stacked")
    specs.append(pre_hc_hidden_spec)
    logits_spec = TensorSpec("logits", [N_RANKS, MAX_LOGIT_ROWS, LM_HEAD_VOCAB], torch.float32, resident="stacked")
    specs.append(logits_spec)
    row_indices_spec = TensorSpec(
        "logit_row_indices", [N_RANKS, MAX_LOGIT_ROWS], torch.int32,
        init_value=init_logit_row_indices,
    )
    specs.append(row_indices_spec)
    specs.append(ScalarSpec("num_tokens", torch.int32, num_tokens))
    return order_specs(l3_mtp_prefill_fwd, specs)


def _golden_hc_head_prefill(x_hc, hc_head_fn, hc_head_scale, hc_head_base):
    import torch

    token_count = x_hc.shape[0]
    shape = x_hc.shape
    x_flat_2d = x_hc.reshape(token_count, HC_DIM).float()
    hc_head_fn = hc_head_fn.float()

    sq_sum = torch.zeros(token_count, 1, dtype=torch.float32)
    for k0 in range(0, HC_DIM, HC_HEAD_RMS_K_TILE):
        x_chunk = x_flat_2d[:, k0 : k0 + HC_HEAD_RMS_K_TILE]
        sq_sum += (x_chunk * x_chunk).sum(dim=1, keepdim=True)
    rsqrt = torch.rsqrt(sq_sum * HC_HEAD_DIM_INV + HC_HEAD_RMS_EPS)

    mix_cols = []
    for h in range(HC_MULT):
        mix_col = torch.zeros(token_count, 1, dtype=torch.float32)
        for k0 in range(0, HC_DIM, HC_HEAD_LINEAR_K_TILE):
            x_chunk = x_flat_2d[:, k0 : k0 + HC_HEAD_LINEAR_K_TILE]
            w_chunk = hc_head_fn[h : h + 1, k0 : k0 + HC_HEAD_LINEAR_K_TILE]
            mix_col += (x_chunk * w_chunk).sum(dim=1, keepdim=True)
        mix_cols.append(mix_col * rsqrt)
    mixes = torch.cat(mix_cols, dim=1).reshape(token_count, HC_MULT)

    pre = torch.sigmoid(mixes * hc_head_scale.float() + hc_head_base.float()) + HC_HEAD_EPS
    x_view = x_hc.float().view(shape)
    if HC_MULT == 4:
        y01 = x_view[:, 0, :] * pre[:, 0:1] + x_view[:, 1, :] * pre[:, 1:2]
        y23 = x_view[:, 2, :] * pre[:, 2:3] + x_view[:, 3, :] * pre[:, 3:4]
        y = y01 + y23
    else:
        y = torch.zeros(token_count, D, dtype=torch.float32)
        for h in range(HC_MULT):
            y += x_view[:, h, :] * pre[:, h : h + 1]

    # Match the kernel's mode="rint" cast (round to nearest, ties to even).
    return y.to(torch.bfloat16)


def golden_mtp_prefill_fwd(tensors):
    import torch

    num_tokens = int(tensors["num_tokens"])

    projected = torch.zeros_like(tensors["prev_hidden_states"])
    for rank in range(N_RANKS):
        projection_tensors = {
            "hidden_states": tensors["hidden_states"][rank],
            "prev_hidden_states": tensors["prev_hidden_states"][rank],
            "enorm_w": tensors["enorm_w"][rank],
            "hnorm_w": tensors["hnorm_w"][rank],
            "e_proj_w": tensors["e_proj_w"][rank],
            "e_proj_w_scale": tensors["e_proj_w_scale"][rank],
            "e_proj_smooth": tensors["e_proj_smooth"][rank],
            "h_proj_w": tensors["h_proj_w"][rank],
            "h_proj_w_scale": tensors["h_proj_w_scale"][rank],
            "h_proj_smooth": tensors["h_proj_smooth"][rank],
            "hidden_states_out": projected[rank],
        }
        golden_mtp_projection(projection_tensors)

    x_attn = torch.zeros_like(projected)
    for rank in range(N_RANKS):
        attention_tensors = {
            "x_hc": projected[rank],
            "hc_attn_fn": tensors["hc_attn_fn"][rank],
            "hc_attn_scale": tensors["hc_attn_scale"][rank],
            "hc_attn_base": tensors["hc_attn_base"][rank],
            "attn_norm_w": tensors["attn_norm_w"][rank],
            "wq_a": tensors["wq_a"][rank],
            "wq_b": tensors["wq_b"][rank],
            "wq_b_scale": tensors["wq_b_scale"][rank],
            "wkv": tensors["wkv"][rank],
            "gamma_cq": tensors["gamma_cq"][rank],
            "gamma_ckv": tensors["gamma_ckv"][rank],
            "freqs_cos": tensors["freqs_cos"][rank, 0],
            "freqs_sin": tensors["freqs_sin"][rank, 0],
            "kv_cache": tensors["kv_cache"][rank],
            "block_table": tensors["ori_block_table"][rank],
            "ori_slot_mapping": tensors["ori_slot_mapping"][rank],
            "position_ids": tensors["position_ids"][rank],
            "attn_sink": tensors["attn_sink"][rank],
            "wo_a": tensors["wo_a"][rank],
            "wo_b": tensors["wo_b"][rank],
            "wo_b_scale": tensors["wo_b_scale"][rank],
            "x_out": x_attn[rank],
            "num_tokens": num_tokens,
        }
        golden_prefill_attention_swa(attention_tensors)

    moe_tensors = dict(tensors)
    moe_tensors["x_hc"] = x_attn
    moe_tensors["x_next"] = tensors["pre_hc_hidden_out"]
    moe_tensors["layer_id"] = MTP_LAYER_ID
    moe_tensors["num_tokens"] = num_tokens
    golden_prefill_moe(moe_tensors)

    for rank in range(N_RANKS):
        x_head = _golden_hc_head_prefill(
            tensors["pre_hc_hidden_out"][rank],
            tensors["mtp_hc_head_fn"][rank],
            tensors["mtp_hc_head_scale"][rank],
            tensors["mtp_hc_head_base"][rank],
        )
        tensors["hidden_out"][rank] = golden_rms_norm(x_head, tensors["mtp_norm_w"][rank])

    lm_head_tensors = {
        "hidden_states": tensors["hidden_out"],
        "lm_head_weight": tensors["lm_head_weight"],
        "logit_row_indices": tensors["logit_row_indices"],
        "logits": tensors["logits"],
    }
    golden_lm_head(lm_head_tensors)


def main():
    parser = argparse.ArgumentParser(description="DeepSeek-V4 MTP packed-prefill forward driver.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument(
        "--ep", type=int, default=N_RANKS, choices=[2, 4, 8],
        help="EP world size / rank count (parsed at import by prefill_moe).",
    )
    parser.add_argument(
        "-d", "--device", type=str, default=",".join(str(i) for i in range(N_RANKS)),
        help=f"comma-separated device ids; need at least {N_RANKS}",
    )
    parser.add_argument("--start-pos", type=int, default=0)
    parser.add_argument("--num-tokens", type=int, default=T)
    parser.add_argument("--ori-block-num", type=int, default=BLOCK_NUM)
    parser.add_argument(
        "--output-mode",
        choices=("validate", "device-resident"),
        default="validate",
        help=(
            "validate: copy outputs to host and run golden checks; "
            "device-resident: keep hidden/pre-HC/logits on device and skip golden/readback"
        ),
    )
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--enable-scope-stats", action="store_true", default=False)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    if args.execution_mode:
        parser.error("this entry requires hardware; --sim is unsupported")

    print(f"[RUN] output_mode={args.output_mode}", flush=True)

    device_ids = [int(d) for d in args.device.split(",")]
    assert len(device_ids) >= N_RANKS, f"need at least {N_RANKS} devices, got {device_ids}"

    result = run(
        fn=l3_mtp_prefill_fwd,
        specs=build_tensor_specs(
            start_pos=args.start_pos,
            num_tokens=args.num_tokens,
            ori_block_num=args.ori_block_num,
            output_mode=args.output_mode,
        ),
        golden_fn=golden_mtp_prefill_fwd if args.output_mode == "validate" else None,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        save_data=False,
        config=dict(
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(device_ids=device_ids[:N_RANKS], num_sub_workers=0),
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            enable_chip_swimlane=args.enable_chip_swimlane,
            enable_scope_stats=args.enable_scope_stats,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "kv_cache": ratio_allclose(atol=1e-4, rtol=1e-2, max_error_ratio=0.01),
            "hidden_out": ratio_reldiff(diff_thd=0.02, pct_thd=0.05, valid_rows=args.num_tokens, valid_axis=1),
            "pre_hc_hidden_out": ratio_reldiff(diff_thd=0.02, pct_thd=0.05, valid_rows=args.num_tokens, valid_axis=1),
            "logits": ratio_allclose(atol=1e-2, rtol=1e-2, max_error_ratio=0.06),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
