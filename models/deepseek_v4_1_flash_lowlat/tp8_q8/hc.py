# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 HC coefficient generation, stream collapse, residual expansion, and final collapse."""

from __future__ import annotations

import pypto.language as pl

from .checkpoint import up_hc
from .mixers import hc_four


@pl.jit.inline
def hc_linear(
    x_hc: pl.Tensor,
    function: pl.Tensor,
    row_tile: pl.constexpr,
    k_tile: pl.constexpr,
):
    """Project HC coefficients in FP32 split-K tiles."""
    mixes_partials = pl.create_tensor([64, 32], dtype=pl.FP32)
    with pl.spmd(4, name_hint="mix_columns", allow_early_resolve=True):
        hc_four(x_hc, function, mixes_partials)
    return mixes_partials


@pl.jit.inline(auto_scope=False)
def hc_norm_quant_from_collapsed(
    collapsed: pl.Tensor,
    sq_partials: pl.Tensor,
    norm_weight: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    x_norm: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    hc_inv_rms: pl.Tensor,
    write_bf16: pl.constexpr,
    emit_hc_inv_rms: pl.constexpr,
):
    store = pl.cast(1, pl.INT32)
    if not write_bf16:
        store = pl.cast(0, pl.INT32)
    with pl.spmd(41, name_hint="up_hc_quant", allow_early_resolve=True):
        up_hc(collapsed, sq_partials, norm_weight, x_norm, payload, scales, hc_inv_rms, num_tokens, store)
    return payload, scales
