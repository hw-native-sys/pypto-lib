# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native routed projection for the TP8 six-token target path."""

from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.runtime import pto_isa_include_dir

_KERNELS = Path(__file__).parent / "kernels"
_INCLUDES = (pto_isa_include_dir(), _KERNELS)
_SOURCE = _KERNELS / "routed_mx4_ring.cpp"
_LUT_SOURCE = _KERNELS / "routed_mx4_lut.cpp"
MX4_LUT_BYTES = 7936
MX4_ROWS = 48


@pl.jit.extern(core_type="aiv", aiv_source=_LUT_SOURCE, include_dirs=_INCLUDES)
def _initialize_lut(lut: pl.InOut[pl.Tensor[[1, MX4_LUT_BYTES], pl.UINT8]]):
    ...


@pl.jit.inline(auto_scope=False)
def routed_mx4_lut(lut: pl.Tensor[[1, MX4_LUT_BYTES], pl.UINT8]):
    with pl.spmd(1, name_hint="routed_mx4_lut"):
        _initialize_lut(lut)


@pl.jit.extern(core_type="mixed", aic_source=_SOURCE, aiv_source=_SOURCE,
               include_dirs=_INCLUDES, dual_aiv_dispatch=True)
def expert_routed_mx4(
    lut: pl.Tensor[[1, MX4_LUT_BYTES], pl.UINT8],
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor,
    w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor, coeff: pl.Tensor,
    shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_s2: pl.Tensor,
    payload: pl.InOut[pl.Tensor], backing: pl.InOut[pl.Tensor],
    wire: pl.InOut[pld.DistributedTensor], wire_row: pl.Scalar[pl.INDEX],
    x4: pl.InOut[pl.Tensor], s4: pl.InOut[pl.Tensor],
    h4: pl.InOut[pl.Tensor], hs4: pl.InOut[pl.Tensor],
):
    ...
