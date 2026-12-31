# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-row BF16 RMSNorm with FP32 accumulation and gain."""

import pypto.language as pl

from models.deepseek_v4_1_flash_dsl.config import HIDDEN, RMS_EPS


REDUCTION_TILE = 8


@pl.jit.inline
def rms_norm(
    x: pl.Tensor[[1, HIDDEN], pl.BF16],
    weight: pl.Tensor[[1, HIDDEN], pl.BF16],
    normalized: pl.Tensor[[1, HIDDEN], pl.BF16],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="decode_rmsnorm"):
        value = pl.cast(x[:, :], pl.FP32)
        # Fold into eight partial sums and keep the reduced column 32-byte aligned.
        lanes = pl.reshape(value, [REDUCTION_TILE, HIDDEN // REDUCTION_TILE])
        partials = pl.reshape(pl.row_sum(pl.mul(lanes, lanes)), [1, REDUCTION_TILE])
        panel = pl.full([REDUCTION_TILE, REDUCTION_TILE], dtype=pl.FP32, value=0.0)
        square_sum = pl.row_sum(pl.col_expand(panel, partials))
        variance = pl.add(pl.mul(square_sum, 1.0 / HIDDEN), RMS_EPS)
        inv_rms = pl.rsqrt(variance, high_precision=True)
        unit = pl.reshape(pl.row_expand_mul(lanes, inv_rms), [1, HIDDEN])
        gain = pl.cast(weight[:, :], pl.FP32)
        normalized[:, :] = pl.cast(pl.mul(unit, gain), pl.BF16, mode="rint")
    return normalized
