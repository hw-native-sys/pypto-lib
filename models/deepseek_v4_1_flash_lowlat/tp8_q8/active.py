# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""MXFP4 routed FFN with a shared MXFP8 down projection."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

KERNELS = Path(__file__).resolve().parent / "kernels"
INCLUDES = (pto_isa_include_dir(), KERNELS)


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "routed_expert.cpp",
    aiv_source=KERNELS / "routed_expert.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def expert_chain(
    x: pl.Tensor,
    sx: pl.Tensor,
    w13: pl.Tensor,
    s13: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    ids: pl.Tensor,
    count: pl.Tensor,
    coeff: pl.Tensor,
    b: pl.Tensor,
    sb: pl.Tensor,
    shared: pl.Tensor,
    ss: pl.Tensor,
    h: pl.Out[pl.Tensor],
    sh: pl.Out[pl.Tensor],
    y: pl.Out[pl.Tensor],
): ...


@pl.jit.inline(auto_scope=False)
def one_ffn(
    x: pl.Tensor,
    sx: pl.Tensor,
    w13: pl.Tensor,
    s13: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    ids: pl.Tensor,
    count: pl.Tensor,
    coeff: pl.Tensor,
    b: pl.Tensor,
    sb: pl.Tensor,
    shared: pl.Tensor,
    ss: pl.Tensor,
    h: pl.Tensor,
    sh: pl.Tensor,
    y: pl.Tensor,
):
    with pl.spmd(32, name_hint="ffn_pair", sync_start=True, allow_early_resolve=True):
        expert_chain(x, sx, w13, s13, w2, s2, ids, count, coeff, b, sb, shared, ss, h, sh, y)
    return y
