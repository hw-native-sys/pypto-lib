# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""BF16-weight router and compact token-indexed expert plan."""

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.config import D, DSPARK_SPEC_TOKENS, ROUTE_SCALE, ROUTE_TOPK
from models.deepseek_v4_1_flash_lowlat.decode_shapes import MAX_ROUTES, M_TILE, VERIFY_ROWS
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS
from models.deepseek_v4_1_flash_lowlat.validation import validate

GATE_SPLITS = 4
GATE_PANELS = 8
GATE_SCORE_CLUSTERS = GATE_PANELS * GATE_SPLITS
ROUTE_STRIDE = 8


@pl.jit.extern(core_type="aic", source=KERNELS / "moe_gate_scores.cpp", include_dirs=(pto_isa_include_dir(),))
def _gate_scores(
    x: pl.Tensor, w: pl.Tensor, logits: pl.Out[pl.Tensor], experts: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return logits


@pl.jit.extern(core_type="aiv", source=KERNELS / "moe_gate_route.cpp", include_dirs=(pto_isa_include_dir(),))
def _gate_route(
    logits: pl.Tensor, bias: pl.Tensor, active: pl.Tensor,
    ids: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor], expert_ids: pl.Out[pl.Tensor], counts: pl.Out[pl.Tensor],
    tokens: pl.Out[pl.Tensor], slot_weights: pl.Out[pl.Tensor], reverse: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], experts: pl.Scalar[pl.INDEX], topk: pl.Scalar[pl.INDEX],
    max_routes: pl.Scalar[pl.INDEX], guard_inactive: pl.Scalar[pl.INDEX], route_scale: pl.Scalar[pl.FP32],
    expert_groups: pl.Scalar[pl.INDEX], rank: pl.Scalar[pl.INT32],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor]:
    return ids, weights, expert_ids, counts, tokens, slot_weights, reverse


@pl.jit.inline(auto_scope=False)
def gate_scores(
    x: pl.Tensor, w: pl.Tensor, experts_count: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
    cluster_limit: pl.constexpr,
):
    """Score the router with BF16 operands and FP32 accumulation."""
    logits = pl.create_tensor([GATE_SPLITS * M_TILE, experts_count], dtype=pl.FP32)
    workers = pl.min(cluster_limit, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="gate_scores", deps=[ready], allow_early_resolve=True) as scored:
        logits = _gate_scores(x, w, logits, experts_count)
    return logits, scored


@pl.jit.inline(auto_scope=False)
def gate_route(
    logits: pl.Tensor, bias: pl.Tensor, ids: pl.Tensor, weights: pl.Tensor,
    expert_ids: pl.Tensor, counts: pl.Tensor, tokens: pl.Tensor, slot_weights: pl.Tensor, reverse: pl.Tensor,
    rows: pl.constexpr, scored: pl.Scalar[pl.TASK_ID],
    experts_count: pl.constexpr, route_topk: pl.constexpr, max_routes: pl.constexpr,
    active: pl.Tensor, guard_inactive: pl.constexpr,
    expert_groups: pl.constexpr, rank: pl.Scalar[pl.INT32],
):
    """Select routes and build compact token lists from the router scores."""
    with pl.spmd(1, name_hint="moe_gate_route", deps=[scored], allow_early_resolve=True) as planned:
        ids, weights, expert_ids, counts, tokens, slot_weights, reverse = _gate_route(
            logits, bias, active, ids, weights, expert_ids, counts, tokens, slot_weights, reverse,
            rows, experts_count, route_topk, max_routes, guard_inactive, ROUTE_SCALE, expert_groups, rank)
    return ids, weights, planned


@pl.jit.inline(auto_scope=False)
def gate(
    x: pl.Tensor, w: pl.Tensor, bias: pl.Tensor, ids: pl.Tensor, weights: pl.Tensor,
    expert_ids: pl.Tensor, counts: pl.Tensor, tokens: pl.Tensor, slot_weights: pl.Tensor, reverse: pl.Tensor,
    rows: pl.constexpr, ready: pl.Scalar[pl.TASK_ID],
    experts_count: pl.constexpr, route_topk: pl.constexpr, max_routes: pl.constexpr,
    active: pl.Tensor, guard_inactive: pl.constexpr,
    expert_groups: pl.constexpr, rank: pl.Scalar[pl.INT32],
):
    """Route with FP32 scores and BF16 operands."""
    logits, scored = gate_scores(x, w, experts_count, ready, GATE_SCORE_CLUSTERS)
    return gate_route(
        logits, bias, ids, weights, expert_ids, counts, tokens, slot_weights, reverse,
        rows, scored, experts_count, route_topk, max_routes, active, guard_inactive, expert_groups, rank)


@pl.jit.inline(auto_scope=False)
def route_group(
    ids: pl.Tensor, weights: pl.Tensor, expert_ids: pl.Tensor, counts: pl.Tensor,
    slot_tokens: pl.Tensor, slot_weights: pl.Tensor, reverse: pl.Tensor,
    rows: pl.constexpr, dep: pl.Scalar[pl.TASK_ID] = None,
    route_topk: pl.constexpr = ROUTE_TOPK, max_routes: pl.constexpr = MAX_ROUTES,
):
    """Build bounded per-expert M16 token lists and preserve the input route order."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="route_plan", deps=[dep], allow_early_resolve=True) as ready:
        for initial in pl.range(max_routes):
            pl.write(expert_ids, [0, initial], pl.cast(-1, pl.INT32))
            pl.write(counts, [0, initial], pl.cast(0, pl.INT32))
        nslots = pl.cast(0, pl.INT32)
        for token in pl.range(rows):
            for choice in pl.range(route_topk):
                pl.write(reverse, [token, choice], pl.cast(-1, pl.INT32))
                expert = pl.read(ids, [token, choice])
                if expert >= 0:
                    slot = pl.cast(-1, pl.INT32)
                    for candidate in pl.range(nslots):
                        candidate_id = pl.read(expert_ids, [0, candidate])
                        candidate_count = pl.read(counts, [0, candidate])
                        if slot < 0 and candidate_id == expert and candidate_count < M_TILE:
                            slot = pl.cast(candidate, pl.INT32)
                    if slot < 0:
                        slot = nslots
                        nslots = pl.cast(nslots + 1, pl.INT32)
                        pl.write(expert_ids, [0, slot], expert)
                    lane = pl.read(counts, [0, slot])
                    pl.write(counts, [0, slot], pl.cast(lane + 1, pl.INT32))
                    pl.write(slot_tokens, [slot, lane], pl.cast(token, pl.INT32))
                    pl.write(slot_weights, [slot, lane], pl.read(weights, [token, choice]))
                    pl.write(reverse, [token, choice], pl.cast(slot * M_TILE + lane, pl.INT32))
        pl.write(counts, [0, max_routes], nslots)
    return ready


def golden_gate(x, weight, bias, route_topk=ROUTE_TOPK):
    logits = x.float() @ weight.float().T
    score = torch.nn.functional.softplus(logits).sqrt()
    index = torch.argsort(score + bias, dim=-1, descending=True, stable=True)[:, :route_topk]
    picked = score.gather(1, index)
    return index.int(), picked / picked.sum(-1, keepdim=True) * ROUTE_SCALE


def golden_route_group(ids, weights, *, expert_groups=1, expert_group=0):
    """Group row entries without coalescing duplicate weighted routes."""
    expert_ids = []
    tokens = []
    values = []
    reverse = torch.full_like(ids, -1)
    for token, row in enumerate(ids.tolist()):
        for choice, expert in enumerate(row):
            if expert < 0 or expert % expert_groups != expert_group:
                continue
            expert //= expert_groups
            slot = next((i for i, e in enumerate(expert_ids) if e == expert and len(tokens[i]) < M_TILE), None)
            if slot is None:
                slot = len(expert_ids)
                expert_ids.append(expert)
                tokens.append([])
                values.append([])
            reverse[token, choice] = slot * M_TILE + len(tokens[slot])
            tokens[slot].append(token)
            values[slot].append(weights[token, choice].item())
    return expert_ids, tokens, values, reverse


@pl.jit(auto_scope=False)
def gate_entry(
    x: pl.Tensor, w: pl.Tensor, bias: pl.Tensor, ids: pl.Out[pl.Tensor], weights: pl.Out[pl.Tensor],
    expert_ids: pl.Out[pl.Tensor], counts: pl.Out[pl.Tensor], tokens: pl.Out[pl.Tensor],
    route_weight: pl.Out[pl.Tensor], reverse: pl.Out[pl.Tensor], rows: pl.constexpr,
    experts_count: pl.constexpr, route_topk: pl.constexpr, max_routes: pl.constexpr,
):
    """Route a batch-one input and produce compact expert token lists."""
    start = pl.system.task_invalid()
    ids, weights, _ = gate(x, w, bias, ids, weights, expert_ids, counts, tokens, route_weight, reverse,
                           rows, start, experts_count, route_topk, max_routes, ids, False, 1, 0)
    return ids, weights, expert_ids, counts, tokens, route_weight, reverse


def build(g):
    return [
        TensorSpec("x", [M_TILE, D], torch.bfloat16),
        TensorSpec("w", [g.experts_count, D], torch.bfloat16),
        TensorSpec("bias", [1, g.experts_count], torch.float32),
        TensorSpec("ids", [g.rows, ROUTE_STRIDE], torch.int32),
        TensorSpec("weights", [g.rows, ROUTE_STRIDE], torch.float32),
        TensorSpec("expert_ids", [1, 64], torch.int32),
        TensorSpec("counts", [1, 64], torch.int32),
        TensorSpec("tokens", [g.max_routes, M_TILE], torch.int32),
        TensorSpec("route_weight", [g.max_routes, M_TILE], torch.float32),
        TensorSpec("reverse", [g.rows, ROUTE_STRIDE], torch.int32),
        ScalarSpec("rows", torch.int32, g.rows),
        ScalarSpec("experts_count", torch.int32, g.experts_count),
        ScalarSpec("route_topk", torch.int32, g.route_topk),
        ScalarSpec("max_routes", torch.int32, g.max_routes),
    ]


def check(g):
    x = torch.ones(g.rows, D, dtype=torch.bfloat16)
    w = torch.zeros(g.experts_count, D, dtype=torch.bfloat16)
    bias = torch.zeros(1, g.experts_count)
    ids, weights = golden_gate(x, w, bias, g.route_topk)
    torch.testing.assert_close(ids[0], torch.arange(g.route_topk, dtype=torch.int32))
    torch.testing.assert_close(weights.sum(-1), torch.full((g.rows,), ROUTE_SCALE))
    ids[:] = 7
    group_ids, tokens, routes, reverse = golden_route_group(ids, weights)
    assert all(e == 7 for e in group_ids)
    assert sum(map(len, tokens)) == g.rows * g.route_topk
    for row in range(g.rows):
        for route in range(g.route_topk):
            group, slot = divmod(int(reverse[row, route]), M_TILE)
            assert tokens[group][slot] == row
            assert routes[group][slot] == weights[row, route].item()
    assert not golden_route_group(ids.fill_(-1), weights)[0]

    assigned = torch.arange(g.rows * g.route_topk, dtype=torch.int32).reshape(g.rows, g.route_topk)
    for groups in (4, 8):
        recovered = torch.full_like(assigned, -1)
        for owner in range(groups):
            local, tokens, values, reverse = golden_route_group(
                assigned, weights, expert_groups=groups, expert_group=owner)
            for row, choice in (reverse >= 0).nonzero().tolist():
                slot, lane = divmod(int(reverse[row, choice]), M_TILE)
                assert recovered[row, choice] == -1
                assert tokens[slot][lane] == row
                assert values[slot][lane] == weights[row, choice].item()
                recovered[row, choice] = local[slot] * groups + owner
        torch.testing.assert_close(recovered, assigned, atol=0, rtol=0)


if __name__ == "__main__":
    validate(gate_entry, build, check, row_choices=(*VERIFY_ROWS, DSPARK_SPEC_TOKENS))
