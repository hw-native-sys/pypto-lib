# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 Engram FP8 lookup, dequantization, projection and residual gating."""

import pypto.language as pl
import pypto.language.distributed as pld

from ..engram import (
    ENGRAM_K,
    HC_MULT,
    KV_OUT,
    KV_OUT_LOCAL,
    PROJECTION_N_TILE,
    D,
    _engram_gate_unmasked,
    engram_allgather,
    engram_proj,
)
from . import INCLUDES, KERNELS

COLUMNS = 768
N0 = 48006168
N1 = 48016682
MAP = 129408


@pl.jit.extern(core_type="aiv", source=KERNELS / "engram.cpp", include_dirs=INCLUDES)
def lookup_rows(
    ids: pl.Tensor,
    meta: pl.Tensor,
    hash_params: pl.Tensor,
    e0: pl.Tensor,
    s0: pl.Tensor,
    e1: pl.Tensor,
    s1: pl.Tensor,
    window: pl.InOut[pld.DistributedTensor],
    signal: pl.InOut[pld.DistributedTensor],
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    phase: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def fetch_ngrams(
    ids: pl.Tensor,
    meta: pl.Tensor,
    hash_params: pl.Tensor,
    e0: pl.Tensor,
    s0: pl.Tensor,
    e1: pl.Tensor,
    s1: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
):
    # Two eight-row lookups share one exchange. A 768-column
    # shard contains exactly 24 local group-32 scales.
    payload = pl.create_tensor([32, ENGRAM_K], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([32, ENGRAM_K // 32], dtype=pl.FP8E8M0)
    with pl.spmd(16, name_hint="lookup_ngrams", sync_start=True):
        lookup_rows(
            ids, meta, hash_params, e0, s0, e1, s1, window, signal, payload, scales, rank, pl.cast(1, pl.INT32)
        )
    return payload, scales


@pl.jit.inline(auto_scope=False)
def engram(
    source: pl.Tensor[[32, ENGRAM_K], pl.FP8E4M3FN],
    codes: pl.Tensor[[32, ENGRAM_K // 32], pl.FP8E8M0],
    layer: pl.Scalar[pl.INDEX],
    wkv_weight: pl.Tensor[[ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, KV_OUT_LOCAL], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor,
    out: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Project one layer, gather its K/V shards and gate the residual."""
    payload = pl.slice(source, [16, ENGRAM_K], [layer * 16, 0])
    scales = pl.slice(codes, [16, ENGRAM_K // 32], [layer * 16, 0])
    tokens = pl.tensor.dim(x, 0)
    if tokens > 0:
        local = pl.create_tensor([tokens, KV_OUT_LOCAL], dtype=pl.BF16)
        projected = engram_proj(
            payload,
            wkv_weight,
            scales,
            wkv_scale,
            local,
            tokens,
            16,
            PROJECTION_N_TILE,
            256,
            8,
            False,
            2,
            2,
            1,
            3,
            2,
            k_tile=1024,
        )
        kv = pl.create_tensor([tokens, KV_OUT], dtype=pl.BF16)
        # The two projections publish to disjoint windows. Only the
        # gate reads x, which orders it after the previous TP result.
        kv = engram_allgather(projected, window, signal, kv, rank, layer, pl.system.task_invalid())
        result = _engram_gate_unmasked(kv, weight, x, out, tokens)
    else:
        result = ready
    return result
