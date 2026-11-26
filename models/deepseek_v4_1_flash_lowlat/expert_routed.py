# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Three-stage M16 routed experts with direct token indexing and N-panel grids."""

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.config import D, INTER, ROUTE_TOPK, SWIGLU_LIMIT
from models.deepseek_v4_1_flash_lowlat.decode_shapes import MAX_ROUTES, M_TILE
from models.deepseek_v4_1_flash_lowlat.gate import ROUTE_STRIDE, golden_route_group, route_group
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS, activate
from models.deepseek_v4_1_flash_lowlat.utils import FP8, activation_values, quantize_activation, weight_fixture, weight_values
from models.deepseek_v4_1_flash_lowlat.validation import validate

SOURCE = KERNELS / "expert_routed_mxfp4_m16.cpp"
W13_SOURCE = KERNELS / "expert_routed_w13_m16.cpp"
PANEL_TILE = 64


@pl.jit.extern(core_type="mixed", aic_source=SOURCE, aiv_source=SOURCE, dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _routed(
    a: pl.Tensor, a_scale: pl.Tensor, b: pl.Tensor, b_scale: pl.Tensor, expert_ids: pl.Tensor,
    counts: pl.Tensor, tokens: pl.Tensor, out: pl.Out[pl.Tensor],
    k: pl.Scalar[pl.INDEX], n: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX], begin: pl.Scalar[pl.INDEX],
    count_index: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit.extern(core_type="mixed", aic_source=W13_SOURCE, aiv_source=W13_SOURCE, dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _routed_w13(
    a: pl.Tensor, a_scale: pl.Tensor, b: pl.Tensor, b_scale: pl.Tensor, expert_ids: pl.Tensor,
    counts: pl.Tensor, tokens: pl.Tensor, out: pl.Out[pl.Tensor],
    w3: pl.Tensor, s3: pl.Tensor, up: pl.Out[pl.Tensor],
    k: pl.Scalar[pl.INDEX], n: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX], begin: pl.Scalar[pl.INDEX],
    count_index: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return out, up


@pl.jit.inline(auto_scope=False)
def routed_hidden(
    a: pl.Tensor, a_scale: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    expert_ids: pl.Tensor, counts: pl.Tensor, tokens: pl.Tensor, weights: pl.Tensor,
    inter: pl.constexpr, valid: pl.constexpr,
    plan: pl.Scalar[pl.TASK_ID], quantized: pl.Scalar[pl.TASK_ID],
):
    """Project W1 and W3 in 64-column N panels and quantize the gated result."""
    projected_gate = pl.create_tensor([MAX_ROUTES, M_TILE, inter], dtype=pl.BF16)
    projected_up = pl.create_tensor([MAX_ROUTES, M_TILE, inter], dtype=pl.BF16)
    workers = pl.system.available_cluster_count()
    with pl.spmd(workers, name_hint="routed_w13", deps=[plan, quantized]) as projected:
        projected_gate, projected_up = _routed_w13(
            a, a_scale, w1, s1, expert_ids, counts, tokens, projected_gate, w3, s3, projected_up,
            D, inter, inter, 0, MAX_ROUTES,
        )
    return activate(projected_gate, projected_up, weights, counts, inter, valid, MAX_ROUTES, projected, projected)


@pl.jit.inline(auto_scope=False)
def routed_band(
    a: pl.Tensor, a_scale: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, expert_ids: pl.Tensor, counts: pl.Tensor,
    tokens: pl.Tensor, out: pl.Tensor, inter: pl.constexpr, width: pl.constexpr,
    begin: pl.Scalar[pl.INDEX], activated: pl.Scalar[pl.TASK_ID],
):
    """Project an independent W2 band with FP32 accumulation and writeback."""
    with pl.spmd(pl.system.available_cluster_count(), name_hint="routed_w2_band", deps=[activated], allow_early_resolve=True) as ready:
        out = _routed(a, a_scale, w2, s2, expert_ids, counts, tokens, out,
                      inter, D, width, begin, MAX_ROUTES)
    return out, ready


def golden_hidden(x, w1, w3, weights, *, valid=None):
    gate = (x.float() @ w1.float()).bfloat16().float().clamp_max(SWIGLU_LIMIT)
    up = (x.float() @ w3.float()).bfloat16().float().clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    h = torch.nn.functional.silu(gate) * up * weights.reshape(-1, 1)
    payload, scale = quantize_activation(h, upward=True, valid_cols=valid)
    return activation_values(payload, scale)


@pl.jit(auto_scope=False)
def routed_entry(
    a: pl.Tensor, a_scale: pl.Tensor, ids: pl.Tensor, weights: pl.Tensor,
    w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    expert_ids: pl.Out[pl.Tensor], counts: pl.Out[pl.Tensor], tokens: pl.Out[pl.Tensor],
    route_weight: pl.Out[pl.Tensor], reverse: pl.Out[pl.Tensor], out: pl.Out[pl.Tensor],
    rows: pl.constexpr, inter: pl.constexpr, valid: pl.constexpr, band: pl.constexpr,
):
    """Compile compact routing, direct-indexed W13, and FP32 W2."""
    start = pl.system.task_invalid()
    plan = route_group(ids, weights, expert_ids, counts, tokens, route_weight, reverse, rows, start)
    h, hs, activated = routed_hidden(a, a_scale, w1, s1, w3, s3,
                                    expert_ids, counts, tokens, route_weight, inter, valid, plan, start)
    out, _ = routed_band(h, hs, w2, s2, expert_ids, counts, tokens, out, inter, band, 0, activated)
    return expert_ids, counts, tokens, route_weight, reverse, out


def build(g):
    experts = 8
    return [
        TensorSpec("a", [M_TILE, D], FP8),
        TensorSpec("a_scale", [1, M_TILE * D // 32], torch.uint8),
        TensorSpec("ids", [g.rows, ROUTE_STRIDE], torch.int32),
        TensorSpec("weights", [g.rows, ROUTE_STRIDE], torch.float32),
        TensorSpec("w1", [experts, D, g.inter_pad // 2], torch.uint8),
        TensorSpec("s1", [experts, D // 32, g.inter_pad], torch.uint8),
        TensorSpec("w3", [experts, D, g.inter_pad // 2], torch.uint8),
        TensorSpec("s3", [experts, D // 32, g.inter_pad], torch.uint8),
        TensorSpec("w2", [experts, g.inter_pad, D // 2], torch.uint8),
        TensorSpec("s2", [experts, g.inter_pad // 32, D], torch.uint8),
        TensorSpec("expert_ids", [1, 64], torch.int32),
        TensorSpec("counts", [1, 64], torch.int32),
        TensorSpec("tokens", [MAX_ROUTES, M_TILE], torch.int32),
        TensorSpec("route_weight", [MAX_ROUTES, M_TILE], torch.float32),
        TensorSpec("reverse", [g.rows, ROUTE_STRIDE], torch.int32),
        TensorSpec("out", [MAX_ROUTES, M_TILE, g.local_d], torch.float32),
        ScalarSpec("rows", torch.int32, g.rows),
        ScalarSpec("inter", torch.int32, g.inter_pad),
        ScalarSpec("valid", torch.int32, g.inter_valid),
        ScalarSpec("band", torch.int32, g.local_d),
    ]


def check(g):
    rng = torch.Generator().manual_seed(87)
    x = torch.randn(g.rows, 64, generator=rng).bfloat16()
    a, sc = quantize_activation(x)
    x = activation_values(a, sc)
    w1 = weight_values(weight_fixture(64, INTER, rng, fp4=True))
    w3 = weight_values(weight_fixture(64, INTER, rng, fp4=True))
    w2 = weight_values(weight_fixture(INTER, 64, rng, fp4=True))
    routes = torch.rand(g.rows, generator=rng)
    unsharded = golden_hidden(x, w1, w3, routes) @ w2
    parts = []
    for first in range(0, INTER, g.inter_valid):
        last = first + g.inter_valid
        padding = g.inter_pad - g.inter_valid
        a1 = torch.nn.functional.pad(w1[:, first:last], (0, padding))
        a3 = torch.nn.functional.pad(w3[:, first:last], (0, padding))
        a2 = torch.nn.functional.pad(w2[first:last], (0, 0, 0, padding))
        h = golden_hidden(x, a1, a3, routes, valid=g.inter_valid)
        assert torch.count_nonzero(h[:, g.inter_valid:]) == 0
        parts.append(h @ a2)
    total = parts[0].clone()
    for part in parts[1:]:
        total += part
    torch.testing.assert_close(total, unsharded, atol=3e-6, rtol=3e-5)
    repeated = torch.zeros(g.rows, ROUTE_TOPK, dtype=torch.int32)
    slot_ids, tokens, _, _ = golden_route_group(repeated, torch.ones_like(repeated).float())
    assert len(slot_ids) == (g.rows * ROUTE_TOPK + M_TILE - 1) // M_TILE
    assert sum(map(len, tokens)) == g.rows * ROUTE_TOPK
    assert not golden_route_group(repeated.fill_(-1), torch.ones_like(repeated).float())[0]


if __name__ == "__main__":
    validate(routed_entry, build, check)
