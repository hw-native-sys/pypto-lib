# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""B=1, K=7 draft attention and output projection on the TP8 shard."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

KERNELS = Path(__file__).resolve().parent / "kernels"
INCLUDES = (pto_isa_include_dir(), KERNELS)


@pl.jit.extern(core_type="aiv", source=KERNELS / "pool_eight.cpp", include_dirs=INCLUDES)
def pool_eight(
    kv: pl.Tensor,
    score: pl.Tensor,
    positions: pl.Tensor,
    gamma: pl.Tensor,
    blocks: pl.Tensor,
    slots: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    state: pl.InOut[pl.Tensor],
    latent: pl.InOut[pl.Tensor],
    cache: pl.InOut[pl.Tensor],
): ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=KERNELS / "spark_out.cpp",
    aiv_source=KERNELS / "spark_out.cpp",
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def spark_out(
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
    staging: pl.Out[pl.Tensor],
    payload: pl.Out[pl.Tensor],
    scale: pl.Out[pl.Tensor],
    latent: pl.Out[pl.Tensor],
    sf: pl.Out[pl.Tensor],
    partial: pl.Out[pl.Tensor],
): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "kv_live.cpp", include_dirs=INCLUDES)
def spark_window(
    key: pl.Tensor,
    gain: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor],
): ...
