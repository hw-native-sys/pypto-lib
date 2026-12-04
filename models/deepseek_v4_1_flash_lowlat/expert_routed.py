# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""M16 routed experts with parallel W13 projections and banded W2."""

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.config import D, DSPARK_SPEC_TOKENS, INTER, SWIGLU_LIMIT
from models.deepseek_v4_1_flash_lowlat.decode_shapes import MAX_ROUTES, M_TILE, VERIFY_ROWS
from models.deepseek_v4_1_flash_lowlat.gate import ROUTE_STRIDE, golden_route_group, route_group
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS
from models.deepseek_v4_1_flash_lowlat.utils import FP8, activation_values, quantize_activation, weight_fixture, weight_values
from models.deepseek_v4_1_flash_lowlat.validation import validate

SOURCE = KERNELS / "expert_routed_mxfp4_m16.cpp"
W13_SOURCE = KERNELS / "moe_w13_dual_aiv.cpp"


@pl.jit.extern(core_type="mixed", aic_source=SOURCE, aiv_source=SOURCE, dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _routed(
    a: pl.Tensor, a_scale: pl.Tensor, b: pl.Tensor, b_scale: pl.Tensor, expert_ids: pl.Tensor,
    counts: pl.Tensor, tokens: pl.Tensor, out: pl.Out[pl.Tensor],
    k: pl.Scalar[pl.INDEX], n: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX], begin: pl.Scalar[pl.INDEX],
    count_index: pl.Scalar[pl.INDEX], packed_width: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit.extern(core_type="mixed", aic_source=W13_SOURCE, aiv_source=W13_SOURCE, dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _routed_w13(
    a: pl.Tensor, a_scale: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    expert_ids: pl.Tensor, counts: pl.Tensor, tokens: pl.Tensor, weights: pl.Tensor,
    payload: pl.Out[pl.Tensor], scale: pl.Out[pl.Tensor], inter: pl.Scalar[pl.INDEX],
    valid: pl.Scalar[pl.INDEX], slots: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return payload, scale


W13_PROJECT = KERNELS / "moe_w13_project.cpp"


@pl.jit.extern(core_type="mixed", aic_source=W13_PROJECT, aiv_source=W13_PROJECT, dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _routed_w13_project(
    a: pl.Tensor, a_scale: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    expert_ids: pl.Tensor, counts: pl.Tensor, values: pl.Out[pl.Tensor],
    k: pl.Scalar[pl.INDEX], inter: pl.Scalar[pl.INDEX], slots: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return values


@pl.jit.extern(core_type="aiv", source=KERNELS / "moe_w13_activate.cpp", include_dirs=(pto_isa_include_dir(),))
def _routed_swiglu(
    values: pl.Tensor, counts: pl.Tensor, tokens: pl.Tensor, weights: pl.Tensor,
    payload: pl.Out[pl.Tensor], scale: pl.Out[pl.Tensor], inter: pl.Scalar[pl.INDEX],
    valid: pl.Scalar[pl.INDEX], slots: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return payload, scale


@pl.jit.inline(auto_scope=False)
def routed_hidden(
    a: pl.Tensor, a_scale: pl.Tensor, w1: pl.Tensor, s1: pl.Tensor, w3: pl.Tensor, s3: pl.Tensor,
    expert_ids: pl.Tensor, counts: pl.Tensor, tokens: pl.Tensor, weights: pl.Tensor,
    inter: pl.constexpr, valid: pl.constexpr,
    plan: pl.Scalar[pl.TASK_ID], quantized: pl.Scalar[pl.TASK_ID], max_routes: pl.constexpr = MAX_ROUTES,
    reserve: pl.Scalar[pl.INDEX] = 0,
):
    """Project gate and up panels in parallel, then gather and quantize the live routes."""
    payload = pl.create_tensor([max_routes, M_TILE, inter], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([max_routes, 1, M_TILE * inter // 32], dtype=pl.UINT8)
    workers = pl.max(1, pl.system.available_cluster_count() - reserve)
    if inter <= 320:
        values = pl.create_tensor([2 * max_routes, M_TILE, inter], dtype=pl.BF16)
        with pl.spmd(workers, name_hint="routed_w13_project", deps=[plan, quantized], allow_early_resolve=True) as projected:
            values = _routed_w13_project(a, a_scale, w1, s1, w3, s3, expert_ids, counts, values, D, inter, max_routes)
        with pl.spmd(pl.system.available_aiv_count(), name_hint="routed_swiglu",
                     deps=[projected], allow_early_resolve=True) as split_ready:
            payload, scales = _routed_swiglu(values, counts, tokens, weights, payload, scales, inter, valid, max_routes)
        ready = split_ready
    else:
        with pl.spmd(workers, name_hint="routed_w13", deps=[plan, quantized], allow_early_resolve=True) as dual_ready:
            payload, scales = _routed_w13(a, a_scale, w1, s1, w3, s3, expert_ids, counts, tokens, weights,
                                          payload, scales, inter, valid, max_routes)
        ready = dual_ready
    return payload, scales, ready


@pl.jit.inline(auto_scope=False)
def routed_band(
    a: pl.Tensor, a_scale: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor, expert_ids: pl.Tensor, counts: pl.Tensor,
    tokens: pl.Tensor, out: pl.Tensor, inter: pl.constexpr, width: pl.constexpr, packed_width: pl.constexpr,
    begin: pl.Scalar[pl.INDEX], activated: pl.Scalar[pl.TASK_ID], max_routes: pl.constexpr = MAX_ROUTES,
    reserve: pl.Scalar[pl.INDEX] = 0,
):
    """Project an independent W2 band with FP32 accumulation and writeback."""
    workers = pl.max(1, pl.system.available_cluster_count() - reserve)
    with pl.spmd(workers, name_hint="routed_w2", deps=[activated], allow_early_resolve=True) as ready:
        out = _routed(a, a_scale, w2, s2, expert_ids, counts, tokens, out,
                      inter, D, width, begin, max_routes, packed_width)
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
    route_topk: pl.constexpr, max_routes: pl.constexpr,
):
    """Compile compact routing, direct-indexed W13, and FP32 W2."""
    start = pl.system.task_invalid()
    plan = route_group(ids, weights, expert_ids, counts, tokens, route_weight, reverse, rows, start, route_topk, max_routes)
    h, hs, activated = routed_hidden(a, a_scale, w1, s1, w3, s3,
                                    expert_ids, counts, tokens, route_weight, inter, valid, plan, start, max_routes, 0)
    out, _ = routed_band(h, hs, w2, s2, expert_ids, counts, tokens, out, inter, band, band, 0, activated, max_routes, 0)
    return expert_ids, counts, tokens, route_weight, reverse, out


def build(g):
    experts = 8
    return [
        TensorSpec("a", [M_TILE, D], FP8),
        TensorSpec("a_scale", [1, M_TILE * D // 32], torch.uint8),
        TensorSpec("ids", [g.rows, ROUTE_STRIDE], torch.int32),
        TensorSpec("weights", [g.rows, ROUTE_STRIDE], torch.float32),
        TensorSpec("w1", [experts, D * g.inter_pad // 2], torch.uint8),
        TensorSpec("s1", [experts, D // 32, g.inter_pad], torch.uint8),
        TensorSpec("w3", [experts, D * g.inter_pad // 2], torch.uint8),
        TensorSpec("s3", [experts, D // 32, g.inter_pad], torch.uint8),
        TensorSpec("w2", [experts, g.inter_pad * D // 2], torch.uint8),
        TensorSpec("s2", [experts, g.inter_pad // 32, D], torch.uint8),
        TensorSpec("expert_ids", [1, 64], torch.int32),
        TensorSpec("counts", [1, 64], torch.int32),
        TensorSpec("tokens", [g.max_routes, M_TILE], torch.int32),
        TensorSpec("route_weight", [g.max_routes, M_TILE], torch.float32),
        TensorSpec("reverse", [g.rows, ROUTE_STRIDE], torch.int32),
        TensorSpec("out", [g.max_routes, M_TILE, g.local_d], torch.float32),
        ScalarSpec("rows", torch.int32, g.rows),
        ScalarSpec("inter", torch.int32, g.inter_pad),
        ScalarSpec("valid", torch.int32, g.inter_valid),
        ScalarSpec("band", torch.int32, g.local_d),
        ScalarSpec("route_topk", torch.int32, g.route_topk),
        ScalarSpec("max_routes", torch.int32, g.max_routes),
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
    repeated = torch.zeros(g.rows, g.route_topk, dtype=torch.int32)
    slot_ids, tokens, _, _ = golden_route_group(repeated, torch.ones_like(repeated).float())
    assert len(slot_ids) == (g.rows * g.route_topk + M_TILE - 1) // M_TILE
    assert sum(map(len, tokens)) == g.rows * g.route_topk
    assert not golden_route_group(repeated.fill_(-1), torch.ones_like(repeated).float())[0]


def check_n_split(g):
    """Verify identical K reductions after adaptive W1/W3 and W2 panel scheduling."""
    rng = torch.Generator().manual_seed(179)
    valid = g.inter_valid
    k = g.inter_pad
    for experts, active in ((6, 6), (15, 3), (15, 5), (15, 15)):
        for clusters in (32, 36):
            for cols, width, projections in ((64, k, 2), (k, g.local_d, 1)):
                if cols == 64:
                    lhs = torch.randint(-2, 3, (active, 5, cols), generator=rng).float()
                else:
                    lhs = torch.randint(-2, 3, (active, 5, cols), generator=rng).float()
                    lhs[..., valid:] = 0
                rhs = torch.randint(-2, 3, (active, projections, cols, width), generator=rng).float()
                want = lhs[:, None] @ rhs
                panel = 64 if active * projections * ((width + 127) // 128) < clusters else 128
                result = torch.empty_like(want)
                jobs = [(ex, projection, col) for ex in range(active) for projection in range(projections)
                        for col in range(0, width, panel)]
                for worker in range(clusters):
                    for ex, projection, col in jobs[worker::clusters]:
                        result[ex, projection, :, col:col + panel] = lhs[ex] @ rhs[ex, projection, :, col:col + panel]
                assert active <= experts
                torch.testing.assert_close(result, want, rtol=0, atol=0)


if __name__ == "__main__":
    validate(routed_entry, build, check, row_choices=(*VERIFY_ROWS, DSPARK_SPEC_TOKENS))
