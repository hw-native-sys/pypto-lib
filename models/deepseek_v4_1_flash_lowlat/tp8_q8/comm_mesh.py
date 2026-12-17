# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""TP embedding, BF16 mesh exchange and HC stream operations."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from ..config import TP_SIZE
from ..hc import HC_DIM
from . import INCLUDES, KERNELS


@pl.jit.inline
def clear_mesh_signals(completion_anchor: pl.Tensor, mesh_signal: pld.DistributedTensor):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_mesh_signals"):
        anchor = pl.read(completion_anchor, [0])
        for peer in pl.range(TP_SIZE):
            pl.write(mesh_signal, [peer, 0], pl.cast(0, pl.INT32))
        pl.write(completion_anchor, [0], anchor)


SYNC = False
TP = 8


@pl.jit.extern(core_type="aiv", source=KERNELS / "exchange.hpp", include_dirs=INCLUDES)
def exchange(
    x: pl.Tensor,
    residual: pl.Tensor,
    post: pl.Tensor,
    mix: pl.Tensor,
    pre: pl.Tensor,
    window: pl.InOut[pld.DistributedTensor],
    y: pl.Out[pl.Tensor],
    z: pl.Out[pl.Tensor],
    sq: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INT32],
    group: pl.Scalar[pl.INT32],
    collapse: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def mesh_post(
    x: pl.Tensor,
    residual: pl.Tensor,
    post: pl.Tensor,
    mix: pl.Tensor,
    y: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
    pre: pl.Tensor,
    z: pl.Tensor,
    sq: pl.Tensor,
    active_only: pl.constexpr,
    collapse: pl.constexpr = True,
):
    with pl.spmd(64, name_hint="mesh_post", sync_start=SYNC, allow_early_resolve=True) as done:
        exchange(
            x,
            residual,
            post,
            mix,
            pre,
            window,
            y,
            z,
            sq,
            rank,
            epoch,
            pl.cast(rows, pl.INT32),
            pl.cast(TP, pl.INT32),
            pl.cast(collapse, pl.INT32),
        )
    return done


@pl.jit.extern(core_type="aiv", source=KERNELS / "token_row.cpp", include_dirs=INCLUDES)
def token_row(
    ids: pl.Tensor,
    table: pl.Tensor,
    window: pl.InOut[pld.DistributedTensor],
    hidden: pl.Out[pl.Tensor],
    mix: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline
def tp_embedding(
    input_ids: pl.Tensor,
    embed_weight: pl.Tensor,
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
):
    with pl.spmd(64, name_hint="embed_direct", sync_start=True, allow_early_resolve=True):
        token_row(input_ids, embed_weight, mesh_window, x_hc, pre_mix, rank, epoch, pl.cast(rows, pl.INT32))
    return x_hc, pre_mix


@pl.jit.extern(core_type="aic", source=KERNELS / "mix_whole.hpp", include_dirs=INCLUDES)
def hc_four(x: pl.Tensor, w: pl.Tensor, partial: pl.Out[pl.Tensor]): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "carry_norm.hpp", include_dirs=INCLUDES)
def up_hc(
    x: pl.Tensor,
    sums: pl.Tensor,
    gamma: pl.Tensor,
    bf: pl.Out[pl.Tensor],
    y: pl.Out[pl.Tensor],
    sy: pl.Out[pl.Tensor],
    inv: pl.Out[pl.Tensor],
    count: pl.Scalar[pl.INT32],
    store: pl.Scalar[pl.INT32],
): ...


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


@pl.jit.extern(core_type="aiv", source=KERNELS / "plane_rms.cpp", include_dirs=INCLUDES)
def plane_rms(x: pl.Tensor, y: pl.Out[pl.Tensor], rows: pl.Scalar[pl.INT32]): ...


@pl.jit.inline
def hc_rms(x_hc: pl.Tensor, inv_rms: pl.Tensor, rms_worker_limit: pl.constexpr):
    """Compute FP32 inverse RMS across the residual streams."""
    t_dim = pl.tensor.dim(x_hc, 0)
    x_flat = pl.reshape(x_hc, [t_dim, HC_DIM])

    with pl.spmd(16, name_hint="rms_rows", allow_early_resolve=True):
        plane_rms(x_flat, inv_rms, pl.cast(t_dim, pl.INT32))
    return inv_rms
