# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the K3.1 expert and complete FFN checks on a physical 950 pair."""
# ci: devices=2
# ci: no-sim

import argparse
import json
from pathlib import Path

import torch

from golden import validate_golden
from models.Kimi.megamoe.layer import (
    LATENT, ROUTED, SHARED, TOP_K, WIDTH, Experts, FeedForward, Weights,
    mega_moe, pack_experts, pack_linear, route,
)
from models.Kimi.megamoe.reference import (
    dense_golden, expand, owned_routes, prototypes, routed_golden, router_golden,
)
from models.Kimi.tp.benchmark import measure
from models.Kimi.tp.transport import run_pair


def _close(actual, expected, label):
    # The independent CPU reference uses tanh and FP32 GEMMs. Measure relative
    # vector error as well as checking the whole tensor for non-finite values.
    a, b = actual.float(), expected.float()
    err = (a - b).norm() / b.norm().clamp_min(1.0e-8)
    print(f"{label} relative L2 {err.item():.6g}, max abs {(a-b).abs().max().item():.6g}", flush=True)
    if not (torch.isfinite(a).all() and err < 0.01):
        raise AssertionError(f"{label} exceeded 1% relative L2 error")


def _routed(op, panels, rows, pattern):
    p = op.pair
    rng = torch.Generator().manual_seed(42 + rows)
    ids = torch.rand(2, rows, ROUTED, generator=rng).topk(TOP_K).indices.int()
    if pattern == "one_owner":
        ids[:] = torch.arange(TOP_K)
    elif pattern == "peer":
        ids[:] = torch.arange(TOP_K) + 100
    elif pattern == "same_slot":
        ids[:] = torch.arange(1, TOP_K + 1) * 28 + 11
    counts, order = owned_routes(ids, p.rank)
    x = torch.randn(2, rows, LATENT, generator=rng)[p.rank].bfloat16()
    if rows >= 8:
        x[0].zero_()
        x[1, :32].zero_()
    probability = torch.rand(2, rows, TOP_K, generator=rng)[p.rank].softmax(-1)
    prefill = rows > 16
    inputs = [z.to(p.device) for z in (x, ids[p.rank], probability)]
    p.barrier()
    y, mapping = op.routed(*inputs, panels, prefill=prefill)
    p.check()
    check, _ = op.routed(*inputs, panels, prefill=prefill)
    p.check()
    got = {"counts": mapping.counts, "live": mapping.origin[-1], "order": mapping.origin[:len(order)],
           "repeat": check}
    ref = {"counts": counts, "live": torch.tensor(len(order), dtype=torch.int32), "order": order, "repeat": y}
    validate_golden(got, ref, rtol=0, atol=0)
    expected = routed_golden(x, ids[p.rank], probability, p.rank, prefill=prefill)
    _close(y.cpu(), expected, f"rank {p.rank} routed {pattern} rows={rows}")


def _matrix(n, k, seed):
    rng = torch.Generator().manual_seed(seed)
    return (torch.randn(n, k, generator=rng) * (0.8 / k**0.5)).bfloat16()


def _shared(rank):
    return FeedForward(_matrix(2 * SHARED, WIDTH, 44 + rank), _matrix(WIDTH, SHARED, 48 + rank))


def _full(op, panels, rounds):
    p = op.pair
    local = _shared(p.rank)
    shared = FeedForward(*(pack_linear(w, p.device) for w in local))
    router = _matrix(ROUTED, WIDTH, 49)
    bias = torch.linspace(-0.02, 0.02, ROUTED)
    down, up = _matrix(LATENT, WIDTH, 50), _matrix(WIDTH, LATENT, 51)
    gamma = torch.linspace(0.7, 1.3, LATENT).bfloat16()
    w = Weights(router.to(p.device), bias.to(p.device), pack_linear(down, p.device), gamma.to(p.device),
                pack_linear(up, p.device), shared, panels)
    results = []
    for rows in (8, 401):
        x = _matrix(rows, WIDTH, 123 + p.rank).float().mul_(100).bfloat16()
        ids, prob = router_golden(x, router, bias)
        xn = x.to(p.device)
        index, probability = route(xn, w.router, w.bias)
        # The choice of experts and their weights are checked independently.
        sorted_ids, perm = ids.sort(1)
        sorted_got, indices = index.cpu().sort(1)
        validate_golden({"experts": sorted_got, "probability": probability.cpu().gather(1, indices)},
                        {"experts": sorted_ids, "probability": prob.gather(1, perm)}, rtol=0, atol=2.0e-6)
        latent = (x.float() @ down.float().t()).bfloat16()
        z = routed_golden(latent, ids, prob, p.rank, prefill=rows > 8).float()
        z = (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1.0e-5) * gamma).bfloat16()
        expected = (z.float() @ up.float().t()).bfloat16() + dense_golden(x, local, _shared(1 - p.rank))
        p.barrier()
        actual = mega_moe(op, xn, w, prefill=rows > 8)
        p.check()
        _close(actual.cpu(), expected, f"rank {p.rank} FFN rows={rows}")
    if rounds:
        for rows in (8, 16, 32, 64, 128, 256, 400, 3200):
            x = _matrix(rows, WIDTH, 512 + p.rank).float().mul_(100).bfloat16().to(p.device)

            def run():
                return mega_moe(op, x, w, prefill=rows >= 400)

            p.barrier()
            first = run()
            p.check()
            live, result = measure(p, f"ffn.bf16.m{rows}", run, rounds, evict_mib=224)
            validate_golden({"repeat": live}, {"repeat": first}, rtol=0, atol=0)
            results.append(result)
    return results


def _run(p, rounds, output):
    op = Experts(p)
    panels = pack_experts(expand(prototypes(p.rank), p.device), p.device)
    for rows, pattern in ((1, "one_owner"), (2, "peer"), (8, "mixed"), (17, "same_slot"), (400, "mixed")):
        _routed(op, panels, rows, pattern)
    results = _full(op, panels, rounds)
    if output and p.rank == 0:
        Path(output).write_text(json.dumps(results, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="Two allocated device indices, separated by a comma")
    parser.add_argument("--rounds", type=int, default=0, help="Optional FFN timing rounds")
    parser.add_argument("--output", help="Path for graph timing samples")
    args = parser.parse_args()
    run_pair(_run, args.rounds, args.output, capacity=320 << 20, devices=args.device)
