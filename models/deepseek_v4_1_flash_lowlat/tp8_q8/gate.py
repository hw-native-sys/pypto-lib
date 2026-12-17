# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""BF16 MoE router projection and top-k weights."""

import pypto.language as pl

from ..config import N_EXPERTS
from ..gate import TOPK, T
from .route import compact, raw_scores


@pl.jit.inline(auto_scope=False)
def route_and_compact(
    xg_buf: pl.Tensor,
    gate_w: pl.Tensor,
    gate_bias: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    active_experts: pl.Tensor,
    route_weights: pl.Tensor,
    count: pl.Tensor,
    slots: pl.constexpr,
    n_experts: pl.constexpr = N_EXPERTS,
    topk: pl.constexpr = TOPK,
):
    active_tokens = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), T))
    logits = pl.create_tensor([8, n_experts], dtype=pl.FP32)
    with pl.spmd(n_experts // 32, name_hint="raw_gate", allow_early_resolve=True):
        raw_scores(xg_buf, gate_w, logits, pl.cast(n_experts, pl.INT32))
    return compact(
        logits, gate_bias, active_experts, route_weights, count, pl.cast(active_tokens, pl.INT32), n_experts
    )
