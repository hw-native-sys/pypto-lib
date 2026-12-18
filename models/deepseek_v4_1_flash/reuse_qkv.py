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

from config import FLASH as M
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
    slots: pl.Tensor, history: pl.Tensor, window: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor],
    next_mix: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor],
    kv_work: pl.Out[pl.Tensor],
):
    ...


def _bind_reuse(rows: int):
    dependencies = ("mhc.cpp", "qkv.cpp", "prefill_qa_kv_proj.cpp", "prefill_reuse.hpp",
                    "qb_short.hpp" if rows == 140 else "qb_long.hpp")
    source = materialize_kernel_source(
        f'#define MHC_QKV\n#define MHC_PREFILL_REUSE\n#define MHC_FIXED_ROWS {rows}\n#include "mhc.cpp"\n',
        *(MHC_SOURCE.parent / name for name in dependencies),
    )
    kernel = pl.jit.extern(
        core_type="mixed", aic_source=source, aiv_source=source, dual_aiv_dispatch=True, include_dirs=MHC_INCLUDES,
    )(_reuse_abi)
    kernel.__name__ = f"_reuse_mhc_qkv_{rows}"
    return kernel


_reuse_short = _bind_reuse(140)
_reuse_long = _bind_reuse(2048)


@pl.jit.inline(auto_scope=False)
def reuse_mhc_qkv(
    previous: pl.Tensor, residual: pl.Tensor, pre: pl.Tensor, post: pl.Tensor, mix: pl.Tensor,
    fn: pl.Tensor, scale: pl.Tensor, base: pl.Tensor, norm: pl.Tensor,
    qa: pl.Tensor, sa: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    kv: pl.Tensor, sk: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    qnorm: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor[[Q_LORA // 32, Q_WIDTH], pl.FP8E8M0, pl.MX_B_NN],
    knorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    slots: pl.Tensor, history: pl.Tensor, window: pl.InOut[pl.Tensor],
    next_residual: pl.Out[pl.Tensor], next_pre: pl.Out[pl.Tensor], next_post: pl.Out[pl.Tensor],
    next_mix: pl.Out[pl.Tensor], payload: pl.Out[pl.Tensor], normalized: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor], query: pl.Out[pl.Tensor], kv_work: pl.Out[pl.Tensor],
):
    """Project a full 140- or 2048-row slice on 32 clusters and publish only the window prefix of KV."""
    if pl.tensor.dim(previous, 0) == 140:
        workspace = pl.create_tensor([140 * 896], dtype=pl.FP32)
        with pl.spmd(32, sync_start=True, name_hint="reuse_mhc_qkv_short"):
            _reuse_short(
                previous, residual, pre, post, mix, fn, scale, base, norm,
                qa, sa, kv, sk, qnorm, qb, sb, knorm, cos, sin, slots, history, window,
                next_residual, next_pre, next_post, next_mix, payload, normalized, workspace, scales, query, kv_work,
            )
    else:
        # Two BF16 batches with a 2112-element stride share the HC workspace.
        long_workspace = pl.create_tensor([2048 * 1056], dtype=pl.FP32)
        with pl.spmd(32, sync_start=True, name_hint="reuse_mhc_qkv_long"):
            _reuse_long(
                previous, residual, pre, post, mix, fn, scale, base, norm,
                qa, sa, kv, sk, qnorm, qb, sb, knorm, cos, sin, slots, history, window,
                next_residual, next_pre, next_post, next_mix, payload, normalized, long_workspace, scales, query, kv_work,
            )
