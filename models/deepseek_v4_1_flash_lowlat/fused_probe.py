# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""M16 MXFP4 bidirectional C2V and V2C probe with 288 valid channels."""

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS
from models.deepseek_v4_1_flash_lowlat.utils import (
    FP8,
    activation_values,
    pack_a_scales,
    quantize_activation,
    weight_fixture,
    weight_values,
)
from models.deepseek_v4_1_flash_lowlat.validation import validate

SOURCE = KERNELS / "expert_routed_mxfp4_m16_fused_probe.cpp"


@pl.jit.extern(core_type="mixed", aic_source=SOURCE, aiv_source=SOURCE, dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _fused(
    a: pl.Tensor,
    a_scale: pl.Tensor,
    w1: pl.Tensor,
    w1_scale: pl.Tensor,
    w3: pl.Tensor,
    w3_scale: pl.Tensor,
    w2: pl.Tensor,
    w2_scale: pl.Tensor,
    route: pl.Tensor,
    out: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit
def fused_probe(
    a: pl.Tensor,
    a_scale: pl.Tensor,
    w1: pl.Tensor,
    w1_scale: pl.Tensor,
    w3: pl.Tensor,
    w3_scale: pl.Tensor,
    w2: pl.Tensor,
    w2_scale: pl.Tensor,
    route: pl.Tensor,
    out: pl.Out[pl.Tensor],
    checked: pl.Out[pl.Tensor],
    rows: pl.constexpr,
):
    """Run the resident MXFP4 chain and copy the result through an A5 PTOAS kernel."""
    with pl.spmd(1, name_hint="m16_mxfp4_fused") as ready:
        out = _fused(a, a_scale, w1, w1_scale, w3, w3_scale, w2, w2_scale, route, out, rows)
    with pl.at(level=pl.Level.CORE_GROUP, deps=[ready]):
        checked[:, :] = out[:, :]
    return out, checked


def build(g):
    return [
        TensorSpec("a", [M_TILE, 64], FP8),
        TensorSpec("a_scale", [M_TILE, 2], torch.uint8),
        TensorSpec("w1", [64, 160], torch.uint8),
        TensorSpec("w1_scale", [2, 320], torch.uint8),
        TensorSpec("w3", [64, 160], torch.uint8),
        TensorSpec("w3_scale", [2, 320], torch.uint8),
        TensorSpec("w2", [320, 64], torch.uint8),
        TensorSpec("w2_scale", [10, 128], torch.uint8),
        TensorSpec("route", [1, M_TILE], torch.float32),
        TensorSpec("out", [M_TILE, 128], torch.float32),
        TensorSpec("checked", [M_TILE, 128], torch.float32),
        ScalarSpec("rows", torch.int32, g.rows),
    ]


def check(g):
    generator = torch.Generator().manual_seed(29)
    a = torch.zeros(M_TILE, 64)
    a[:g.rows] = torch.randn(g.rows, 64, generator=generator)
    payload, codes = quantize_activation(a.bfloat16())
    packed = pack_a_scales(codes)
    torch.testing.assert_close(packed.reshape(M_TILE, 2), codes)
    w1 = weight_fixture(64, 288, generator, n_pad=320, fp4=True)
    w3 = weight_fixture(64, 288, generator, n_pad=320, fp4=True)
    w2 = weight_fixture(288, 128, generator, k_pad=320, fp4=True)
    av = activation_values(payload, codes)
    gate = (av @ weight_values(w1)).bfloat16().float().clamp_max(10)
    up = (av @ weight_values(w3)).bfloat16().float().clamp(-10, 10)
    route = torch.arange(1, M_TILE + 1, dtype=torch.float32).unsqueeze(-1) / M_TILE
    hidden = torch.nn.functional.silu(gate) * up * route
    h, scale = quantize_activation(hidden, upward=True, valid_cols=288)
    actual = activation_values(h, scale) @ weight_values(w2)
    expected = activation_values(h, scale)[:, :288] @ weight_values(w2)[:288]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[g.rows:], torch.zeros_like(actual[g.rows:]))


if __name__ == "__main__":
    validate(fused_probe, build, check)
