# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Top-k for one request and stable first-occurrence expert compaction."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

KERNELS = Path(__file__).resolve().parent / "kernels"
INCLUDES = (pto_isa_include_dir(), KERNELS)
SHARED_BLOCKS = 16


@pl.jit.extern(core_type="aiv", source=KERNELS / "select_experts.cpp", include_dirs=INCLUDES)
def select_gate(x: pl.Tensor, bias: pl.Tensor, pairs: pl.Out[pl.Tensor], n: pl.Scalar[pl.INT32]): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "scan_slots.cpp", include_dirs=INCLUDES)
def compact_gate(
    pairs: pl.Tensor,
    ids: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    count: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INT32],
    n: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def compact(
    x: pl.Tensor,
    bias: pl.Tensor,
    ids: pl.Tensor,
    weights: pl.Tensor,
    count: pl.Tensor,
    rows: pl.Scalar[pl.INT32],
    n: pl.constexpr,
):
    pairs = pl.create_tensor([8, 16], dtype=pl.INT32)
    with pl.spmd(8, name_hint="rank_rows", allow_early_resolve=True):
        select_gate(x, bias, pairs, pl.cast(n, pl.INT32))
    with pl.spmd(1, name_hint="compress_experts", allow_early_resolve=True):
        compact_gate(pairs, ids, weights, count, rows, pl.cast(n, pl.INT32))
    return count


@pl.jit.extern(core_type="aic", source=KERNELS / "stream_gate.cpp", include_dirs=INCLUDES)
def raw_scores(x: pl.Tensor, w: pl.Tensor, scores: pl.Out[pl.Tensor], n: pl.Scalar[pl.INT32]): ...


@pl.jit.extern(core_type="aic", source=KERNELS / "even_shared.cpp", include_dirs=INCLUDES)
def shared_columns(
    x: pl.Tensor,
    s: pl.Tensor,
    g: pl.Tensor,
    sg: pl.Tensor,
    u: pl.Tensor,
    su: pl.Tensor,
    gate: pl.Out[pl.Tensor],
    up: pl.Out[pl.Tensor],
): ...
