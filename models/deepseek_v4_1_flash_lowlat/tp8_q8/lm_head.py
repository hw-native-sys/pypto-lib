# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Local vocabulary projection, distributed verification and seven Markov steps."""

import pypto.language as pl
import pypto.language.distributed as pld

from ..config import T_PAD, TP_SIZE, VOCAB_PER_TP, D
from ..lm_head import LAST_TILE, LAST_WIDTH, PROJECT_TILE, _lm_project_tile
from . import INCLUDES, KERNELS


@pl.jit.extern(core_type="aiv", source=KERNELS / "select_rows.cpp", include_dirs=INCLUDES)
def choose(
    scores: pl.Tensor,
    proposals: pl.Tensor,
    pos: pl.Tensor,
    win: pl.InOut[pld.DistributedTensor],
    out: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    size: pl.Scalar[pl.INT32],
    step: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def verify_rows(
    scores: pl.Tensor,
    proposals: pl.Tensor,
    pos: pl.Tensor,
    win: pld.DistributedTensor,
    decisions: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
):
    with pl.spmd(8 * TP_SIZE, name_hint="verify_greedy", sync_start=True):
        choose(scores, proposals, pos, win, decisions, rank, pl.cast(TP_SIZE, pl.INT32), pl.cast(0, pl.INT32))
    return decisions


@pl.jit.extern(core_type="aiv", source=KERNELS / "proposals.cpp", include_dirs=INCLUDES)
def publish_chain(
    seq: pl.Tensor,
    anchor: pl.Tensor,
    hidden: pl.Tensor,
    w1: pl.Tensor,
    weight: pl.Tensor,
    draft: pl.Out[pl.Tensor],
    confidence: pl.Out[pl.Tensor],
    prob: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "markov_chain.cpp",
    aiv_source=KERNELS / "markov_chain.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def next_seven(
    base: pl.Tensor,
    anchor: pl.Tensor,
    w1: pl.Tensor,
    w2: pl.Tensor,
    pos: pl.Tensor,
    win: pl.InOut[pld.DistributedTensor],
    local: pl.Out[pl.Tensor],
    seq: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    size: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def greedy_propose(
    base: pl.Tensor,
    hidden: pl.Tensor,
    anchor: pl.Tensor,
    w1: pl.Tensor,
    w2: pl.Tensor,
    weight: pl.Tensor,
    pos: pl.Tensor,
    win: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    draft: pl.Tensor,
    confidence: pl.Tensor,
    prob: pl.Tensor,
):
    seq = pl.create_tensor([7, 8], dtype=pl.INT32)
    parts = pl.create_tensor([32, 8], dtype=pl.INT32)
    with pl.spmd(32, name_hint="markov_chain", sync_start=True):
        next_seven(base, anchor, w1, w2, pos, win, parts, seq, rank, pl.cast(TP_SIZE, pl.INT32))
    with pl.spmd(63, name_hint="publish_chain"):
        publish_chain(seq, anchor, hidden, w1, weight, draft, confidence, prob)
    return draft, confidence, prob


@pl.jit.inline
def local_lm(
    hidden: pl.Tensor,
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    indices: pl.Tensor,
    shard: pl.Tensor,
):
    selected = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    for row in pl.spmd(T_PAD, name_hint="lm_head_select"):
        source = pl.read(indices, [row])
        value = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
        if source >= 0 and source < pl.tensor.dim(hidden, 0):
            value = pl.load(hidden, [source, 0], [1, D])
        pl.store(value, [row, 0], selected)
    for worker in pl.spmd(32, name_hint="lm_head_project"):
        for tile in pl.range(worker, LAST_TILE, 32):
            col = tile * PROJECT_TILE
            acc = _lm_project_tile(selected, weight, col, PROJECT_TILE)
            pl.store(acc, [0, col], shard)
        if worker == LAST_TILE % 32:
            start = LAST_TILE * PROJECT_TILE
            tail = _lm_project_tile(selected, weight, start, LAST_WIDTH)
            pl.store(tail, [0, start], shard)
    return shard
