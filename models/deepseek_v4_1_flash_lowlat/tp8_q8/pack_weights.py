# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One-time device placement after upload, outside the decode dispatch."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

T = 8
E = 15360
ROOT = Path(__file__).resolve().parent / "kernels"
CPP = ROOT / "pack_weights.cpp"
INCS = (pto_isa_include_dir(), ROOT)


@pl.jit.extern(core_type="aiv", source=CPP, include_dirs=INCS)
def repack(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor], n: pl.Scalar[pl.INT32]): ...


@pl.jit(auto_scope=False)
def placement(
    u: pl.InOut[pl.Tensor[[E, 5, 2, 2560, 64], pl.UINT8]],
    d: pl.InOut[pl.Tensor[[E, 20, 320, 128], pl.UINT8]],
    p: pl.InOut[pl.Tensor[[384, 5, 2, 2560, 64], pl.UINT8]],
    q: pl.InOut[pl.Tensor[[3, 128, 20, 320, 128], pl.UINT8]],
):
    with pl.spmd(64, name_hint="init_main"):
        repack(u, d, pl.cast(E, pl.INT32))
    with pl.spmd(64, name_hint="init_probe"):
        repack(p, q, pl.cast(384, pl.INT32))
    return u, d, p, q


@pl.jit.host
def prepare_weights(
    u: pl.InOut[pl.Tensor[[T, E, 5, 2, 2560, 64], pl.UINT8]],
    d: pl.InOut[pl.Tensor[[T, E, 20, 320, 128], pl.UINT8]],
    p: pl.InOut[pl.Tensor[[T, 384, 5, 2, 2560, 64], pl.UINT8]],
    q: pl.InOut[pl.Tensor[[T, 3, 128, 20, 320, 128], pl.UINT8]],
):
    for r in pl.range(T):
        placement(u[r], d[r], p[r], q[r], device=r)
