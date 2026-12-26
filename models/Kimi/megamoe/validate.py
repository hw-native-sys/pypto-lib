# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the K3.1 expert and complete FFN checks on two, four or eight 950 devices."""
# ci: devices=2
# ci: no-sim

import argparse
import json
import os
import tempfile
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

from golden import validate_golden
from models.Kimi.megamoe.group import ExpertGroup
from models.Kimi.megamoe.layer import (
    LATENT, ROUTED, SHARED, TOP_K, WIDTH, ExpertMatrices, Experts, FeedForward, MXProjection, Weights,
    mega_moe, mega_moe_from_routes, pack_experts, pack_projection, route,
)
from models.Kimi.megamoe.reference import (
    expand, mx_linear, owned_routes, prototypes, quantize_mx, routed_golden, router_golden, shared_mx,
)


def _close(actual, expected, label):
    # The independent CPU reference uses tanh and FP32 GEMMs. Measure relative
    # vector error as well as checking the whole tensor for non-finite values.
    a, b = actual.float(), expected.float()
    err = (a - b).norm() / b.norm().clamp_min(1.0e-8)
    print(f"{label} relative L2 {err.item():.6g}, max abs {(a-b).abs().max().item():.6g}", flush=True)
    if not (torch.isfinite(a).all() and err < 0.01):
        raise AssertionError(f"{label} exceeded 1% relative L2 error")


def _route_case(rank, world, rows, pattern):
    rng = torch.Generator().manual_seed(42 + rows)
    ids = torch.rand(world, rows, ROUTED, generator=rng).topk(TOP_K).indices.int()
    if pattern == "one_owner":
        ids[:] = torch.arange(TOP_K)
    elif pattern == "peer":
        for src in range(world):
            ids[src] = torch.arange(TOP_K) + 28 * ((src + 1) % world)
    elif pattern == "same_slot":
        ids[:] = torch.arange(1, TOP_K + 1) * 28 + 11
    counts, order = owned_routes(ids, rank)
    x = torch.randn(world, rows, LATENT, generator=rng)[rank].bfloat16()
    if rows >= 8:
        x[0].zero_()
        x[1, :32].zero_()
    probability = torch.rand(world, rows, TOP_K, generator=rng)[rank].softmax(-1)
    prefill = rows > 16
    expected = routed_golden(x, ids[rank], probability, rank, prefill=prefill, world=world)
    return x.clone(), ids[rank].clone(), probability.clone(), counts, order, expected, prefill, pattern


def _routed(op, panels, case):
    p = op.pair
    x, ids, probability, counts, order, expected, prefill, pattern = case
    rows = x.size(0)
    inputs = [z.to(p.device) for z in (x, ids, probability)]
    p.barrier()
    y, mapping = op.routed(*inputs, panels, prefill=prefill)
    p.check()
    check, _ = op.routed(*inputs, panels, prefill=prefill)
    p.check()
    got = {"counts": mapping.counts, "live": mapping.origin[-1], "order": mapping.origin[:len(order)],
           "repeat": check}
    ref = {"counts": counts, "live": torch.tensor(len(order), dtype=torch.int32), "order": order, "repeat": y}
    validate_golden(got, ref, rtol=0, atol=0)
    _close(y.cpu(), expected, f"rank {p.rank} routed {pattern} rows={rows}")


def _matrix(n, k, seed):
    rng = torch.Generator().manual_seed(seed)
    return (torch.randn(n, k, generator=rng) * (0.8 / k**0.5)).bfloat16()


def _shared(rank):
    return FeedForward(_matrix(2 * SHARED, WIDTH, 44 + rank), _matrix(WIDTH, SHARED, 48 + rank))


def _measure_group(p, rows, run, rounds):
    """Standalone FFN measurement. Synchronization and cache traffic are not timed."""
    source = torch.zeros(224 << 19, dtype=torch.bfloat16, device=p.device)
    target = torch.empty_like(source)
    sync = torch.zeros(8, dtype=torch.float32, device=p.device)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=p.stream):
        result = run()
    events = []
    for i in range(-10, rounds):
        start, stop = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        target.copy_(source)
        dist.all_reduce(sync, group=p.group)
        start.record(p.stream)
        graph.replay()
        stop.record(p.stream)
        if i >= 0:
            events.append((start, stop))
    p.check()
    timing = torch.tensor([a.elapsed_time(b) * 1000 for a, b in events], dtype=torch.float32, device=p.device)
    data = timing.new_empty(rounds * p.world)
    dist.all_gather_into_tensor(data, timing, group=p.group)
    traces = data.view(p.world, rounds).cpu().tolist()
    critical = list(map(max, zip(*traces, strict=True)))
    if not all(0 < us < float("inf") for rank in traces for us in rank):
        raise AssertionError("Invalid device interval")
    return result, {"name": f"ffn.mx.m{rows}", "us": median(critical),
                    "rank_us": traces, "round_max_us": critical}


def example_weights(rank, layer=0):
    """Synthetic FFN weights with layer-local seeds and rank-local expert prototypes."""
    seed = 64 * layer
    router = _matrix(ROUTED, WIDTH, seed + 49)
    bias = torch.linspace(-0.02, 0.02, ROUTED)
    down, up = _matrix(LATENT, WIDTH, seed + 50), _matrix(WIDTH, LATENT, seed + 51)
    gamma = torch.linspace(0.7, 1.3, LATENT).bfloat16()
    return Weights(router, bias, down, gamma, up, _shared(seed + rank), prototypes(seed + rank))


def pack_example(weights):
    """Pack a synthetic FFN once for standalone and composed validation."""
    linear = (weights.latent_down, weights.latent_up, *weights.shared)
    dense = [tuple(pack_projection(*quantize_mx(w), "cpu")) for w in linear]
    panels = pack_experts(expand(weights.experts, "cpu"), "cpu")
    return dict(router=weights.router, bias=weights.bias, gamma=weights.gamma,
                projections=dense, experts=tuple(panels))


def _prepare(rank, world, timing):
    """Create packed tensors and CPU references without initializing an NPU."""
    cases = ((1, "one_owner"), (2, "peer"), (8, "mixed"), (17, "same_slot"), (400, "mixed"))
    routed = [_route_case(rank, world, rows, pattern) for rows, pattern in cases]
    weights = example_weights(rank)
    full = []
    for rows in (8, 401):
        x = _matrix(rows, WIDTH, 123 + rank).float().mul_(100).bfloat16()
        ids, prob = router_golden(x, weights.router, weights.bias)
        latent = mx_linear(x, weights.latent_down)
        z = routed_golden(latent, ids, prob, rank, prefill=rows > 8, world=world).float()
        z = (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1.0e-5) * weights.gamma).bfloat16()
        dense = torch.zeros_like(x, dtype=torch.float32)
        partials = [shared_mx(x, _shared(src)) for src in range(world)]
        for i in range(8):
            src = rank if i == 0 else (rank + 1 + (i - 1) % (world - 1)) % world
            dense += partials[src].float()
        expected = mx_linear(z, weights.latent_up) + dense.bfloat16()
        full.append((x, ids, prob, expected))
    bench = []
    if timing:
        for rows in (8, 16, 32, 64, 128, 256, 400, 3200):
            x = _matrix(rows, WIDTH, 512 + rank).float().mul_(100).bfloat16()
            bench.append(x)
    return dict(world=world, rank=rank, routed=routed, full=full, bench=bench, **pack_example(weights))


def load_weights(data, device):
    """Bind the packed CPU fixture to the selected device."""
    down, up, gate, proj = (MXProjection(a.to(device), b.to(device)) for a, b in data["projections"])
    panels = ExpertMatrices(*(v.to(device) for v in data["experts"]))
    return Weights(data["router"].to(device), data["bias"].to(device), down, data["gamma"].to(device),
                   up, FeedForward(gate, proj), panels)


def _full(op, w, data, rounds):
    p = op.pair
    results = []
    for x, ids, prob, expected in data["full"]:
        rows = x.size(0)
        xn = x.to(p.device)
        index, probability = route(xn, w.router, w.bias)
        sorted_ids, perm = ids.sort(1)
        sorted_got, indices = index.cpu().sort(1)
        validate_golden({"experts": sorted_got, "probability": probability.cpu().gather(1, indices)},
                        {"experts": sorted_ids, "probability": prob.gather(1, perm)}, rtol=0, atol=2.0e-6)
        p.barrier()
        actual = mega_moe(op, xn, w, prefill=rows > 8)
        routed = mega_moe_from_routes(op, xn, index, probability, w, prefill=rows > 8)
        p.check()
        validate_golden({"delta": routed}, {"delta": actual}, rtol=0, atol=0)
        _close(actual.cpu(), expected, f"rank {p.rank} FFN rows={rows}")
    if rounds:
        for input_cpu in data["bench"]:
            rows = input_cpu.size(0)
            x = input_cpu.to(p.device)

            def run():
                return mega_moe(op, x, w, prefill=rows >= 400)

            p.barrier()
            first = run()
            p.check()
            live, result = _measure_group(p, rows, run, rounds)
            validate_golden({"repeat": live}, {"repeat": first}, rtol=0, atol=0)
            results.append(result)
    return results


def _run(p, rounds, output, prepared):
    op = Experts(p)
    if prepared:
        path = Path(prepared) / f"rank-{p.rank}.pt"
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (data["world"], data["rank"]) != (op.world, p.rank) or (rounds and not data["bench"]):
            raise ValueError("Regenerate the inputs for this group and timing mode")
    else:
        data = _prepare(p.rank, op.world, rounds > 0)
    weights = load_weights(data, p.device)
    for case in data["routed"]:
        _routed(op, weights.experts, case)
    results = _full(op, weights, data, rounds)
    if output and p.rank == 0:
        Path(output).write_text(json.dumps(results, allow_nan=False), encoding="utf-8")


def _group_worker(rank, devices, directory, rounds, output, prepared):
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    torch.npu.set_device(devices[rank])
    torch.npu.set_stream(torch.npu.Stream(device=devices[rank]))
    root = Path(directory)
    dist.init_process_group("hccl", init_method=(root / "group").as_uri(), rank=rank, world_size=len(devices))
    try:
        group = ExpertGroup(root / "windows")
        try:
            _run(group, rounds, output, prepared)
        finally:
            group.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=os.getenv("TASK_DEVICE"), help="Comma-separated device indices")
    parser.add_argument("--rounds", type=int, default=0, help="Optional FFN timing rounds")
    parser.add_argument("--output", help="Path for graph timing samples")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, help="Prepare packed weights, inputs and goldens on the CPU and exit")
    mode.add_argument("--prepared", type=Path, help="Read prepacked CPU fixtures from this directory")
    parser.add_argument("--world-size", type=int, choices=(2, 4, 8), help="Group size for --prepare")
    args = parser.parse_args()
    if args.prepare:
        if not args.world_size or args.rounds < 0:
            parser.error("Provide --world-size and nonnegative rounds when preparing inputs")
        torch.set_num_threads(2)
        args.prepare.mkdir(parents=True, exist_ok=True)
        for rank in range(args.world_size):
            path = args.prepare / f"rank-{rank}.pt"
            data = _prepare(rank, args.world_size, args.rounds > 0)
            torch.save(data, path)
            print(f"Prepared {path}", flush=True)
            del data
        raise SystemExit(0)
    if not args.device or args.rounds < 0:
        parser.error("Provide allocated devices and nonnegative rounds")
    devices = [int(value) for value in args.device.split(",")]
    if len(devices) not in (2, 4, 8) or min(devices) < 0 or len(set(devices)) != len(devices):
        parser.error("Expected two, four or eight distinct devices")
    assigned = os.environ.get("TASK_DEVICE")
    if assigned and set(devices) != {int(v) for v in assigned.split(",")}:
        parser.error("Devices must match the task allocation")
    with tempfile.TemporaryDirectory(prefix="kimi-ep-") as directory:
        torch.multiprocessing.spawn(_group_worker, nprocs=len(devices),
                                    args=(devices, directory, args.rounds, args.output, args.prepared))
