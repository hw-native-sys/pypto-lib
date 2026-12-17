# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fixed-shape MX activation contracts for DeepSeek V4.1 Flash 1017."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

KERNELS = Path(__file__).resolve().parent / "kernels"
INCLUDES = (pto_isa_include_dir(), KERNELS)


@pl.jit.extern(core_type="aiv", source=KERNELS / "carry_norm.cpp", include_dirs=INCLUDES)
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


@pl.jit.extern(core_type="aiv", source=KERNELS / "mx_query.cpp", include_dirs=INCLUDES)
def up_query(
    x: pl.Tensor,
    sums: pl.Tensor,
    gamma: pl.Tensor,
    bf: pl.Out[pl.Tensor],
    y: pl.Out[pl.Tensor],
    sy: pl.Out[pl.Tensor],
    count: pl.Scalar[pl.INT32],
): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "mx_rotate.cpp", include_dirs=INCLUDES)
def up_rotate(
    x: pl.Tensor,
    c: pl.Tensor,
    s: pl.Tensor,
    y: pl.Out[pl.Tensor],
    sy: pl.Out[pl.Tensor],
    count: pl.Scalar[pl.INT32],
): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "mx_rows.cpp", include_dirs=INCLUDES)
def up_input(
    x: pl.Tensor,
    y: pl.Out[pl.Tensor],
    sy: pl.Out[pl.Tensor],
    width: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32],
): ...


@pl.jit.extern(core_type="aiv", source=KERNELS / "mx_hidden.cpp", include_dirs=INCLUDES)
def up_shared(a: pl.Tensor, b: pl.Tensor, y: pl.Out[pl.Tensor], sy: pl.Out[pl.Tensor]): ...
