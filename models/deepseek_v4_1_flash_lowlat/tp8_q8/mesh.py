# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""AIV row distribution and ordered residual fold."""

from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.runtime import pto_isa_include_dir

KERNELS = Path(__file__).resolve().parent / "kernels"
INCLUDES = (pto_isa_include_dir(), KERNELS)
SYNC = False
TP = 8


@pl.jit.extern(core_type="aiv", source=KERNELS / "exchange.cpp", include_dirs=INCLUDES)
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
