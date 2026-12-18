# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fused greedy vocabulary heads and cooperative filtering of full distributions."""

import pypto.language as pl
import pypto.language.distributed as pld

from ..config import FLASH, T_PAD, D
from . import INCLUDES, KERNELS

VOCAB = FLASH.vocab_size


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "target_head.cpp",
    aiv_source=KERNELS / "target_head.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def target_head(
    selected: pl.Tensor,
    weight: pl.Tensor,
    proposals: pl.Tensor,
    pos: pl.Tensor,
    win: pl.InOut[pld.DistributedTensor],
    out: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    size: pl.Scalar[pl.INT32],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "draft_head.cpp",
    aiv_source=KERNELS / "draft_head.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def draft_head(
    weight: pl.Tensor,
    hidden: pl.Tensor,
    confidence_weight: pl.Tensor,
    slots: pl.Tensor,
    generations: pl.Tensor,
    selected: pl.Tensor,
    anchor: pl.Tensor,
    w1: pl.Tensor,
    w2: pl.Tensor,
    pos: pl.Tensor,
    win: pl.InOut[pld.DistributedTensor],
    meta: pl.InOut[pl.Tensor],
    draft: pl.Out[pl.Tensor],
    confidence: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    size: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline
def select_for_head(hidden: pl.Tensor, indices: pl.Tensor):
    selected = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    for row in pl.spmd(T_PAD, name_hint="lm_head_select"):
        source = pl.read(indices, [row])
        value = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
        if source >= 0 and source < pl.tensor.dim(hidden, 0):
            value = pl.load(hidden, [source, 0], [1, D])
        pl.store(value, [row, 0], selected)
    return selected


@pl.jit.extern(core_type="aiv", source=KERNELS / "filter_rows.cpp", include_dirs=INCLUDES)
def filter_rows(
    logits: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    filtered: pl.Out[pl.Tensor],
    work: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def filter_scores(
    logits: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    rows: pl.constexpr,
):
    """Filter eight verification rows or one dependent Markov proposal."""
    filtered = pl.create_tensor([rows, VOCAB], dtype=pl.FP32)
    work = pl.create_tensor([rows, 8192], dtype=pl.FP32)
    with pl.spmd(64, sync_start=True, name_hint="filter_scores"):
        filter_rows(logits, temperatures, top_ks, top_ps, filtered, work, pl.cast(rows, pl.INT32))
    return filtered
