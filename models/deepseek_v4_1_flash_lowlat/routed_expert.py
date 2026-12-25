# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Dual-AIV MXFP4 routed expert projections and MXFP8 activation epilogues."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from .config import DSPARK_INCLUDE_DIR, DSPARK_SPEC_TOKENS

_NZ_SOURCE = Path(__file__).parent / "kernels" / "routed_nz.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_NZ_SOURCE, aiv_source=_NZ_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_moe_nz(
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    ids: pl.Tensor, count: pl.Tensor, coeff: pl.Tensor, shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor, shared_sw: pl.Tensor,
    payload: pl.Out[pl.Tensor], backing: pl.Out[pl.Tensor], partial: pl.Out[pl.Tensor],
):
    """Expand prepacked TP8 weights into FP8 RowPlusOne tiles in the mixed kernel."""
    ...


_MESH_MOE_SOURCE = Path(__file__).parent / "kernels" / "mega_mesh_moe_tp8.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_MESH_MOE_SOURCE, aiv_source=_MESH_MOE_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_mesh_moe_tp8(
    x_hc_in: pl.Tensor,
    attn_pre_mix: pl.Tensor,
    attn_post_mix: pl.Tensor,
    attn_residual_mix: pl.Tensor,
    norm: pl.Tensor,
    function: pl.Tensor,
    hc_scale: pl.Tensor,
    hc_base: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    w13: pl.Tensor,
    s13: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_s1: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_s2: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_s3: pl.Tensor,
    mesh_window: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    attention_hidden: pl.InOut[pl.Tensor],
    partial_bf16: pl.InOut[pl.Tensor],
    next_mix: pl.Out[pl.Tensor],
    moe_hc_mix: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    tokens: pl.Scalar[pl.INT32],
    slots: pl.Scalar[pl.INT32],
):
    """Reduce attention partials, update the HC streams and project the TP8 MoE partial."""
    ...


_DSPARK_MOE_SOURCE = Path(__file__).parent / "kernels" / "mega_dspark_moe_tp8.cpp"
DSPARK_MOE_WORKSPACE_BYTES = 563712 if DSPARK_SPEC_TOKENS == 5 else 606720


@pl.jit.extern(core_type="mixed", aic_source=_DSPARK_MOE_SOURCE, aiv_source=_DSPARK_MOE_SOURCE,
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True)
def mega_dspark_moe_tp8(
    x_hc_in: pl.Tensor,
    attn_pre_mix: pl.Tensor,
    attn_post_mix: pl.Tensor,
    attn_residual_mix: pl.Tensor,
    norm: pl.Tensor,
    function: pl.Tensor,
    hc_scale: pl.Tensor,
    hc_base: pl.Tensor,
    gate_w: pl.Tensor,
    bias: pl.Tensor,
    w13: pl.Tensor,
    s13: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_s1: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_s2: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_s3: pl.Tensor,
    mesh_window: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    attention_hidden: pl.InOut[pl.Tensor],
    partial_bf16: pl.InOut[pl.Tensor],
    next_mix: pl.Out[pl.Tensor],
    moe_hc_mix: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    tokens: pl.Scalar[pl.INT32],
    slots: pl.Scalar[pl.INT32],
):
    """Reduce DSpark attention partials, update the HC streams and project the Top3 MoE partial."""
    ...
