# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Mixed MegaMHC and QKV projection for CP1 prefill Reuse."""

import pypto.language as pl

from config import FLASH as M, PREFILL_MAX_TOKENS
from hc import MHC_INCLUDES, MHC_SOURCE
from utils import materialize_kernel_source

D = M.hidden_size
Q_LORA = M.q_lora_rank
HEAD_DIM = M.head_dim
Q_WIDTH = M.num_attention_heads * HEAD_DIM


def _reuse_abi(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, mix: pl.Tensor,
    fn: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor, kv: pl.Tensor, sk: pl.Tensor, qnorm: pl.Tensor,
    qb: pl.Tensor, sb: pl.Tensor, knorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    slots: pl.Tensor, history: pl.Tensor, positions: pl.Tensor, window: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor],
    next_mix: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
    kv_work: pl.Out[pl.Tensor],
):
    ...


_SOURCE = materialize_kernel_source(
    f'#define MHC_QKV\n#define MHC_PREFILL_REUSE\n#define REUSE_MAX_ROWS {PREFILL_MAX_TOKENS}\n#include "mhc.cpp"\n',
    *(MHC_SOURCE.parent / name for name in (
        "mhc.cpp", "qkv.cpp", "prefill_qa_kv_proj.cpp", "prefill_reuse_qkv.hpp",
        "prefill_qb_column_split.hpp", "prefill_qb_tile_pipeline.hpp", "prefill_qb_proj.hpp",
    )),
)
_reuse_mhc_qkv = pl.jit.extern(
    core_type="mixed", aic_source=_SOURCE, aiv_source=_SOURCE, dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
)(_reuse_abi)


@pl.jit.inline(auto_scope=False)
def can_fuse_reuse(rows: pl.Scalar[pl.INT32]):
    """MegaMHC needs an eight-way K split. Q-B offers 32 column tiles per row tile."""
    workers = pl.system.available_cluster_count()
    complete = workers >= 8 and workers <= 32 and pl.system.available_aiv_count() == 2 * workers
    return rows > 0 and rows <= PREFILL_MAX_TOKENS and complete


@pl.jit.inline(auto_scope=False)
def reuse_mhc_qkv(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, mix: pl.Tensor,
    fn: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    kv: pl.Tensor, sk: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    qnorm: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor[[Q_LORA // 32, Q_WIDTH], pl.FP8E8M0, pl.MX_B_NN],
    knorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    slots: pl.Tensor, history: pl.Tensor, positions: pl.Tensor, window: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor],
    next_mix: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    query: pl.Out[pl.Tensor], kv_work: pl.Out[pl.Tensor],
):
    """Share HC's padded scale pitch and recycle the statistics workspace for Q-A and KV."""
    rows = pl.tensor.dim(previous, 0)
    pitch = (rows + 255) // 256 * 256
    scratch = pl.create_tensor([D // 64 + Q_LORA + HEAD_DIM, pitch], dtype=pl.INT16)
    # Inter-core barriers require every cluster assigned to this run.
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="reuse_mhc_qkv"):
        _reuse_mhc_qkv(
            previous, residual, pre, post, mix, fn, scale, base, norm,
            qa, sa, kv, sk, qnorm, qb, sb, knorm, cos, sin, slots, history, positions, window,
            next_residual, next_pre, next_post, next_mix, payload, normalized, scratch, query, kv_work,
        )
