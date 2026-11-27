# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Routing-independent MXFP8 shared expert with a banded FP32 W2."""

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.config import D, INTER
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.expert_routed import golden_hidden
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS, _project, activate
from models.deepseek_v4_1_flash_lowlat.utils import FP8, activation_values, quantize_activation, weight_fixture, weight_values
from models.deepseek_v4_1_flash_lowlat.validation import validate

SHARED_CLUSTERS = 6
SHARED_W2_TILE = 160


@pl.jit.extern(core_type="aic", source=KERNELS / "moe_shared_w13.cpp", include_dirs=(pto_isa_include_dir(),))
def _shared_w13(
    a: pl.Tensor, a_scale: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    gate: pl.Out[pl.Tensor], up: pl.Out[pl.Tensor], k: pl.Scalar[pl.INDEX], inter: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return gate, up


@pl.jit.inline(auto_scope=False)
def shared_hidden(
    a: pl.Tensor, a_scale: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    inter: pl.constexpr, valid: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
    budget: pl.Scalar[pl.INDEX],
):
    """Share a bounded Cube grid between the two independent projections."""
    gate = pl.create_tensor([M_TILE, inter], dtype=pl.BF16)
    up = pl.create_tensor([M_TILE, inter], dtype=pl.BF16)
    workers = pl.min(pl.min(2 * ((inter + 127) // 128), budget), pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="shared_w13", deps=[ready], allow_early_resolve=True) as projected:
        gate, up = _shared_w13(a, a_scale, w1, s1, w3, s3, gate, up, D, inter)
    return activate(gate, up, ones, counts, inter, valid, 1, projected, projected)


@pl.jit.inline(auto_scope=False)
def shared_down(
    a: pl.Tensor, a_scale: pl.Tensor, w: pl.Tensor, w_scale: pl.Tensor,
    out: pl.Tensor, inter: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
    budget: pl.Scalar[pl.INDEX],
):
    workers = pl.min(budget, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="shared_w2", deps=[ready], allow_early_resolve=True) as projected:
        out = _project(a, a_scale, w, w_scale, out, inter, D, 1, 1, SHARED_W2_TILE, 0, D, 1)
    return out, projected


@pl.jit(auto_scope=False)
def shared_entry(
    a: pl.Tensor, a_scale: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    out: pl.Out[pl.Tensor], inter: pl.constexpr, valid: pl.constexpr,
):
    """Compile the shared W13, activation, and W2 operators."""
    start = pl.system.task_invalid()
    budget = SHARED_CLUSTERS * (1 + inter // INTER)
    h, hs, ready = shared_hidden(a, a_scale, ones, counts, w1, s1, w3, s3, inter, valid, start, budget)
    out, _ = shared_down(h, hs, w2, s2, out, inter, ready, budget)
    return out


def build(g):
    return [
        TensorSpec("a", [M_TILE, D], FP8),
        TensorSpec("a_scale", [1, M_TILE * D // 32], torch.uint8),
        TensorSpec("ones", [1, M_TILE], torch.float32),
        TensorSpec("counts", [1, 8], torch.int32),
        TensorSpec("w1", [D, g.inter_pad], FP8),
        TensorSpec("s1", [D // 32, g.inter_pad], torch.uint8),
        TensorSpec("w3", [D, g.inter_pad], FP8),
        TensorSpec("s3", [D // 32, g.inter_pad], torch.uint8),
        TensorSpec("w2", [g.inter_pad, D], FP8),
        TensorSpec("s2", [g.inter_pad // 32, D], torch.uint8),
        TensorSpec("out", [M_TILE, D], torch.float32),
        ScalarSpec("inter", torch.int32, g.inter_pad),
        ScalarSpec("valid", torch.int32, g.inter_valid),
    ]


def check(g):
    rng = torch.Generator().manual_seed(43)
    x, xs = quantize_activation(torch.randn(g.rows, 64, generator=rng).bfloat16())
    a = activation_values(x, xs)
    w1 = weight_values(weight_fixture(64, INTER, rng))
    w3 = weight_values(weight_fixture(64, INTER, rng))
    w2 = weight_values(weight_fixture(INTER, 64, rng))
    route = torch.ones(g.rows)
    expected = golden_hidden(a, w1, w3, route) @ w2
    actual = torch.zeros_like(expected)
    padding = g.inter_pad - g.inter_valid
    for part in range(g.tp):
        select = slice(part * g.inter_valid, (part + 1) * g.inter_valid)
        g1 = torch.nn.functional.pad(w1[:, select], (0, padding))
        g3 = torch.nn.functional.pad(w3[:, select], (0, padding))
        h = golden_hidden(a, g1, g3, route, valid=g.inter_valid)
        actual += h @ torch.nn.functional.pad(w2[select], (0, 0, 0, padding))
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)


if __name__ == "__main__":
    validate(shared_entry, build, check)
