# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fused greedy and full-distribution TP8 vocabulary heads."""

import pypto.language as pl
import pypto.language.distributed as pld

from ..config import T_PAD, D
from ..dspark_drafter import MAIN_IN
from . import INCLUDES, KERNELS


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
    captured: pl.Tensor,
    projection: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN, pl.NZ],
    projection_scales: pl.Tensor,
    win: pl.InOut[pld.DistributedTensor],
    out: pl.Out[pl.Tensor],
    context_bytes: pl.Out[pl.Tensor],
    context_codes: pl.Out[pl.Tensor],
    draft_columns: pl.Out[pl.Tensor],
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


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "sample_target.cpp",
    aiv_source=KERNELS / "sample_target.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def sample_target(
    selected: pl.Tensor,
    weight: pl.Tensor,
    proposals: pl.Tensor,
    positions: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    state: pl.Tensor,
    captured: pl.Tensor,
    projection: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN, pl.NZ],
    projection_scales: pl.Tensor,
    win: pl.InOut[pld.DistributedTensor],
    done: pl.InOut[pld.DistributedTensor],
    scratch: pl.Out[pl.Tensor],
    decisions: pl.Out[pl.Tensor],
    context_bytes: pl.Out[pl.Tensor],
    context_codes: pl.Out[pl.Tensor],
    draft_columns: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    size: pl.Scalar[pl.INT32],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "sample_draft.cpp",
    aiv_source=KERNELS / "sample_draft.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def sample_draft(
    weight: pl.Tensor,
    hidden: pl.Tensor,
    confidence_weight: pl.Tensor,
    temperature: pl.Tensor,
    top_k: pl.Tensor,
    selected: pl.Tensor,
    anchor: pl.Tensor,
    w1: pl.Tensor,
    w2: pl.Tensor,
    pos: pl.Tensor,
    top_p: pl.Tensor,
    seeds: pl.Tensor,
    slots: pl.Tensor,
    generations: pl.Tensor,
    win: pl.InOut[pld.DistributedTensor],
    done: pl.InOut[pld.DistributedTensor],
    state: pl.InOut[pl.Tensor],
    draft: pl.Out[pl.Tensor],
    confidence: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    size: pl.Scalar[pl.INT32],
): ...
