# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4.1-Flash W8A8 Prefill MoE routing and round scheduling."""

import pypto.language as pl

from config import N_EXPERTS_GLOBAL
from gate import gate_from_fp32
from moe import (
    AUX_WIDTH,
    D,
    META_SLOTS,
    N_LOCAL_EXPERTS,
    SIGNAL_PAD,
    TOPK,
    _local_token_count,
    clear_moe_signals,
    moe_sublayer,
    prefill_ffn_restore,
)
from rmsnorm import prefill_ffn_norm_quant


@pl.jit.inline
def prepare_prefill_routes(
    source: pl.Tensor,
    norm_weight: pl.Tensor,
    gate_weight: pl.Tensor,
    correction_bias: pl.Tensor,
    normed: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    indices: pl.Tensor,
    weights: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    capacity: pl.constexpr,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
    logical_experts: pl.constexpr = N_EXPERTS_GLOBAL,
):
    """Normalize and route the layer's interleaved TP owner rows."""
    local_tokens = _local_token_count(num_tokens, tp_rank)
    if local_tokens > 0:
        gate_input = pl.create_tensor([capacity, D], dtype=pl.FP32)
        row_scales = pl.reshape(scales, [capacity, 1])
        prefill_ffn_norm_quant(source, norm_weight, normed, payload, row_scales, gate_input, local_tokens, tp_rank, capacity)
        gate_from_fp32(
            gate_input, gate_weight, correction_bias, local_tokens, indices, weights, capacity,
            decode=False, n_experts=logical_experts, top_k=top_k,
        )


__all__ = [
    "AUX_WIDTH",
    "META_SLOTS",
    "SIGNAL_PAD",
    "clear_moe_signals",
    "moe_sublayer",
    "prefill_ffn_restore",
    "prepare_prefill_routes",
]
