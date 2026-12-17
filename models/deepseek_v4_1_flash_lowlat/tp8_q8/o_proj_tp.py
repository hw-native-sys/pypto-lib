# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fused sliding-window, indexed and shared-index output projections."""

import pypto.language as pl

from . import INCLUDES, KERNELS


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "swa_out.cpp",
    aiv_source=KERNELS / "swa_out.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def swa_out(
    q: pl.Tensor,
    cache: pl.Tensor,
    indices: pl.Tensor,
    sink: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    wa: pl.Tensor,
    sa: pl.Tensor,
    wb: pl.Tensor,
    sb: pl.Tensor,
    payload: pl.Out[pl.Tensor],
    scale: pl.Out[pl.Tensor],
    latent: pl.Out[pl.Tensor],
    sf: pl.Out[pl.Tensor],
    partial: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "indexed_out.cpp",
    aiv_source=KERNELS / "indexed_out.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def indexed_output(
    pool: pl.Tensor,
    x: pl.Tensor,
    sx: pl.Tensor,
    qb: pl.Tensor,
    sqb: pl.Tensor,
    win: pl.Tensor,
    wi: pl.Tensor,
    ci: pl.Tensor,
    sink: pl.Tensor,
    co: pl.Tensor,
    sn: pl.Tensor,
    wa: pl.Tensor,
    sa: pl.Tensor,
    wb: pl.Tensor,
    sb: pl.Tensor,
    q: pl.Out[pl.Tensor],
    keys: pl.Out[pl.Tensor],
    maxima: pl.Out[pl.Tensor],
    partial: pl.Out[pl.Tensor],
    mx: pl.Out[pl.Tensor],
    sf: pl.Out[pl.Tensor],
    bx: pl.Out[pl.Tensor],
    bs: pl.Out[pl.Tensor],
    out: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "attn_out.hpp",
    aiv_source=KERNELS / "attn_out.hpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def attn_output(
    q: pl.Tensor,
    win: pl.Tensor,
    keys: pl.Tensor,
    wi: pl.Tensor,
    ci: pl.Tensor,
    sink: pl.Tensor,
    co: pl.Tensor,
    sn: pl.Tensor,
    wa: pl.Tensor,
    sa: pl.Tensor,
    wb: pl.Tensor,
    sb: pl.Tensor,
    maxima: pl.Out[pl.Tensor],
    partial: pl.Out[pl.Tensor],
    mx: pl.Out[pl.Tensor],
    sf: pl.Out[pl.Tensor],
    bx: pl.Out[pl.Tensor],
    bs: pl.Out[pl.Tensor],
    out: pl.Out[pl.Tensor],
): ...
