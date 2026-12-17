# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""PyPTO extern contracts for the four fixed-size TP8 projection kernels."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

KERNELS = Path(__file__).resolve().parent / "kernels"
INCLUDES = (pto_isa_include_dir(), KERNELS)


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "index_seed.cpp",
    aiv_source=KERNELS / "index_seed.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def index_seed(
    projected: pl.Tensor,
    total: pl.Tensor,
    gamma: pl.Tensor,
    w: pl.Tensor,
    sw: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    latent: pl.Out[pl.Tensor],
    q: pl.Out[pl.Tensor],
    sq: pl.Out[pl.Tensor],
    idx: pl.Out[pl.Tensor],
    sidx: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "stream_query_a.cpp",
    aiv_source=KERNELS / "stream_query_a.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def latent_kv(
    x: pl.Tensor,
    s: pl.Tensor,
    w: pl.Tensor,
    sw: pl.Tensor,
    v: pl.Tensor,
    sv: pl.Tensor,
    latent: pl.Out[pl.Tensor],
    sums: pl.Out[pl.Tensor],
    key: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "stream_query_b.cpp",
    aiv_source=KERNELS / "stream_query_b.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def query_rotate(
    q: pl.Tensor,
    sq: pl.Tensor,
    w: pl.Tensor,
    sw: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    y: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "up_output.cpp",
    aiv_source=KERNELS / "up_output.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def both_outputs(
    x: pl.Tensor,
    s: pl.Tensor,
    w: pl.Tensor,
    sw: pl.Tensor,
    v: pl.Tensor,
    sv: pl.Tensor,
    y: pl.Out[pl.Tensor],
    sy: pl.Out[pl.Tensor],
    out: pl.Out[pl.Tensor],
): ...
