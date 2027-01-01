# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select one target layer's attention and feed-forward weights from the local TP shard."""

import pypto.language as pl

from .config import (
    D,
    HC_DIM,
    HEAD_DIM,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    MIX_HC,
    MOE_INTER_LOCAL as MOE_INTER,
    MX_GROUP,
    N_EXPERTS,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W13_PANELS,
    ROUTED_W2_PANEL_BYTES,
    ROUTED_W2_PANELS,
    W2_K,
)


@pl.jit.inline(auto_scope=False)
def _slice_attn_weights(
    wl: pl.Scalar[pl.INDEX],
    hc_attn_fn: pl.Tensor,
    hc_attn_scale: pl.Tensor,
    hc_attn_base: pl.Tensor,
    attn_norm_weight: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    attn_sink: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
):
    l_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [wl * MIX_HC, 0])
    l_hc_sc: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [wl * 3])
    l_hc_bs: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_attn_base, [MIX_HC], [wl * MIX_HC])
    l_norm: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_weight, [D], [wl * D])
    l_wqa: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN] = wq_a[wl]
    l_sqa: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0] = pl.slice(
        wq_a_scale, [D // MX_GROUP, Q_LORA], [wl * (D // MX_GROUP), 0]
    )
    l_qn: pl.Tensor[[Q_LORA], pl.BF16] = pl.slice(q_norm_weight, [Q_LORA], [wl * Q_LORA])
    l_wqb: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN] = wq_b[wl]
    l_sqb: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0] = pl.slice(
        wq_b_scale, [Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], [wl * (Q_LORA // MX_GROUP), 0]
    )
    l_wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN] = wkv[wl]
    l_skv: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0] = pl.slice(
        wkv_scale, [D // MX_GROUP, HEAD_DIM], [wl * (D // MX_GROUP), 0]
    )
    l_kvn: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(kv_norm_weight, [HEAD_DIM], [wl * HEAD_DIM])
    l_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(attn_sink, [LOCAL_H], [wl * LOCAL_H])
    l_woa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN] = wo_a[wl]
    l_soa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0] = wo_a_scale[wl]
    l_wob: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN] = wo_b[wl]
    l_sob: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0] = pl.slice(
        wo_b_scale, [LOCAL_O_WIDTH // MX_GROUP, D], [wl * (LOCAL_O_WIDTH // MX_GROUP), 0]
    )
    return (
        l_hc_fn,
        l_hc_sc,
        l_hc_bs,
        l_norm,
        l_wqa,
        l_sqa,
        l_qn,
        l_wqb,
        l_sqb,
        l_wkv,
        l_skv,
        l_kvn,
        l_sink,
        l_woa,
        l_soa,
        l_wob,
        l_sob,
    )


@pl.jit.inline(auto_scope=False)
def _slice_ffn_weights(
    wl: pl.Scalar[pl.INDEX],
    hc_ffn_fn: pl.Tensor,
    hc_ffn_scale: pl.Tensor,
    hc_ffn_base: pl.Tensor,
    ffn_norm_weight: pl.Tensor,
    gate_weight: pl.Tensor,
    correction_bias: pl.Tensor,
    routed_w13: pl.Tensor,
    routed_w13_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_w1_scale: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_w2_scale: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_w3_scale: pl.Tensor,
):
    base = wl * N_EXPERTS
    f_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [wl * MIX_HC, 0])
    f_sc: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [wl * 3])
    f_bs: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_ffn_base, [MIX_HC], [wl * MIX_HC])
    f_norm: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_weight, [D], [wl * D])
    f_gate: pl.Tensor[[N_EXPERTS, D], pl.BF16] = pl.slice(gate_weight, [N_EXPERTS, D], [base, 0])
    f_bias: pl.Tensor[[N_EXPERTS], pl.FP32] = pl.slice(correction_bias, [N_EXPERTS], [base])
    f_w13: pl.Tensor[[N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8] = pl.slice(
        routed_w13, [N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], [base, 0, 0, 0, 0]
    )
    f_s13: pl.Tensor[[N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0] = pl.slice(
        routed_w13_scale, [N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], [base, 0]
    )
    f_w2: pl.Tensor[[N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8] = pl.slice(
        routed_w2, [N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], [base, 0, 0, 0]
    )
    f_s2: pl.Tensor[[N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0] = pl.slice(
        routed_w2_scale, [N_EXPERTS, (W2_K // MX_GROUP) * D], [base, 0]
    )
    f_sw1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w1[wl]
    f_ss1: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = pl.slice(
        shared_w1_scale, [D // MX_GROUP, MOE_INTER], [wl * (D // MX_GROUP), 0]
    )
    f_sw2: pl.Tensor[[W2_K, D], pl.FP8E4M3FN] = shared_w2[wl]
    f_ss2: pl.Tensor[[W2_K // MX_GROUP, D], pl.FP8E8M0] = pl.slice(
        shared_w2_scale, [W2_K // MX_GROUP, D], [wl * (W2_K // MX_GROUP), 0]
    )
    f_sw3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w3[wl]
    f_ss3: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = pl.slice(
        shared_w3_scale, [D // MX_GROUP, MOE_INTER], [wl * (D // MX_GROUP), 0]
    )
    return (
        f_fn,
        f_sc,
        f_bs,
        f_norm,
        f_gate,
        f_bias,
        f_w13,
        f_s13,
        f_w2,
        f_s2,
        f_sw1,
        f_ss1,
        f_sw2,
        f_ss2,
        f_sw3,
        f_ss3,
    )
