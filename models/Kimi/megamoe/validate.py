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
from models.Kimi.megamoe.layer import (
    LATENT, ROUTED, SHARED, TOP_K, WIDTH, ExpertMatrices, Experts, FeedForward, Projection, Weights,
    mega_moe, mega_moe_from_routes, pack_experts, pack_projection, route,
)
from models.Kimi.megamoe.ops import CHUNK
from models.Kimi.megamoe.reference import (
    expand, mx_linear, owned_routes, prototypes, quantize_projection, routed_golden, router_golden, shared_mx,
)

# Standalone validation workloads.
ROUTED_CASES = ((1, "one_owner"), (2, "peer"), (8, "mixed"), (17, "same_slot"), (CHUNK, "mixed"))
FFN_CASES = ((8, False), (401, True))
LIMIT_CASES = ((256, False), (3200, True))


def _check_layout(actual, expected, label):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"{label} expected {expected.dtype} {tuple(expected.shape)}, got {actual.dtype} {tuple(actual.shape)}"
        )


def _compare(actual, expected, *, atol=0):
    """Compare matching tensor layouts and preserve signed zeros in BF16 replay checks."""
    for name, ref in expected.items():
        _check_layout(actual[name], ref, name)

    def values(tensors):
        return {key: t.view(torch.int16) if t.dtype == torch.bfloat16 else t for key, t in tensors.items()}

    validate_golden(values(actual), values(expected), rtol=0, atol=atol)


def _close(actual, expected, label):
    _check_layout(actual, expected, label)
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
    x, ids, probability, _, order, _, prefill, _ = case
    inputs = [z.to(p.device) for z in (x, ids, probability)]
    p.barrier()
    y, mapping = op.routed(*inputs, panels, prefill=prefill)
    p.check()
    check, _ = op.routed(*inputs, panels, prefill=prefill)
    p.check()
    return mapping.counts.cpu(), mapping.origin[-1].cpu(), mapping.origin[:len(order)].cpu(), y.cpu(), check.cpu()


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
    dense = [tuple(pack_projection(*quantize_projection(weight))) for weight in linear]
    w1, s1, w2, s2 = expand(weights.experts, "cpu")
    panels = pack_experts(w1, w2, s1.unflatten(-1, (-1, 2)), s2.unflatten(-1, (-1, 2)))
    return dict(router=weights.router, bias=weights.bias, gamma=weights.gamma,
                projections=dense, experts=tuple(panels))


def _prepare(rank, world, timing, *, check_limits=False):
    """Create packed tensors and CPU references without initializing an NPU."""
    routed = [_route_case(rank, world, rows, pattern) for rows, pattern in ROUTED_CASES]
    weights = example_weights(rank)
    full = []
    for rows, prefill in FFN_CASES + (LIMIT_CASES if check_limits else ()):
        x = _matrix(rows, WIDTH, 123 + rank).float().mul_(100).bfloat16()
        ids, prob = router_golden(x, weights.router, weights.bias)
        latent = mx_linear(x, weights.latent_down)
        z = routed_golden(latent, ids, prob, rank, prefill=prefill, world=world).float()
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
    down, up, gate, proj = (Projection(a.to(device), b.to(device)) for a, b in data["projections"])
    panels = ExpertMatrices(*(v.to(device) for v in data["experts"]))
    return Weights(data["router"].to(device), data["bias"].to(device), down, data["gamma"].to(device),
                   up, FeedForward(gate, proj), panels)


def _full(op, w, x, prefill):
    p = op.pair
    xn = x.to(p.device)
    index, probability = route(xn, w.router, w.bias)
    p.barrier()
    actual = mega_moe(op, xn, w, prefill=prefill)
    routed = mega_moe_from_routes(op, xn, index, probability, w, prefill=prefill)
    p.check()
    return index.cpu(), probability.cpu(), actual.cpu(), routed.cpu()


def _validate(data, outputs):
    rank = data["rank"]
    if len(data["routed"]) != len(ROUTED_CASES) or not data["full"]:
        raise ValueError(f"Incomplete fixture for rank {rank}")
    for case, result in zip(data["routed"], outputs["routed"], strict=True):
        x, _, _, counts, order, expected, _, pattern = case
        histogram, live, origin, y, repeat = result
        got = {"counts": histogram, "live": live, "order": origin, "repeat": repeat}
        ref = {"counts": counts, "live": torch.tensor(len(order), dtype=torch.int32), "order": order, "repeat": y}
        _compare(got, ref)
        _close(y, expected, f"rank {rank} routed {pattern} rows={x.size(0)}")
    for case, result in zip(data["full"], outputs["full"], strict=True):
        x, ids, prob, expected = case
        index, probability, actual, routed = result
        _check_layout(probability, prob, "probability")
        sorted_ids, perm = ids.sort(1)
        sorted_got, indices = index.sort(1)
        got = {"experts": sorted_got, "probability": probability.gather(1, indices)}
        ref = {"experts": sorted_ids, "probability": prob.gather(1, perm)}
        _compare(got, ref, atol=2.0e-6)
        _compare({"delta": routed}, {"delta": actual})
        label = f"rank {rank} FFN rows={x.size(0)}"
        _close(actual, expected, label)
        if x.size(0) > CHUNK:
            for start in range(0, x.size(0), CHUNK):
                block = slice(start, start + CHUNK)
                _close(actual[block], expected[block], f"{label} block={start // CHUNK}")


def _benchmark(op, w, data, rounds):
    p = op.pair
    results = []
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


def _load(directory, rank, world):
    path = directory / f"rank-{rank}.pt"
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (data["world"], data["rank"]) != (world, rank):
        raise ValueError(f"Expected rank {rank} of {world} in {path}")
    return data


def _run(p, rounds, output, prepared, save_outputs):
    op = Experts(p)
    if prepared:
        data = _load(prepared, p.rank, op.world)
        if rounds and not data["bench"]:
            raise ValueError("Regenerate the inputs for this group and timing mode")
    else:
        data = _prepare(p.rank, op.world, rounds > 0)
    weights = load_weights(data, p.device)
    routed = [_routed(op, weights.experts, case) for case in data["routed"]]
    modes = dict(FFN_CASES + LIMIT_CASES)
    full = [_full(op, weights, x, modes[x.size(0)]) for x, *_ in data["full"]]
    outputs = dict(world=op.world, rank=p.rank, routed=routed, full=full)
    if save_outputs:
        path = save_outputs / f"rank-{p.rank}.pt"
        torch.save(outputs, path)
        print(f"Saved {path} for CPU validation", flush=True)
        return
    _validate(data, outputs)
    results = _benchmark(op, weights, data, rounds)
    if output and p.rank == 0:
        Path(output).write_text(json.dumps(results, allow_nan=False), encoding="utf-8")


def _group_worker(rank, devices, directory, rounds, output, prepared, save_outputs):
    import torch_npu  # noqa: F401
    from models.Kimi.megamoe.group import ExpertGroup

    torch.set_num_threads(1)
    torch.npu.set_device(devices[rank])
    torch.npu.set_stream(torch.npu.Stream(device=devices[rank]))
    root = Path(directory)
    dist.init_process_group(
        "hccl", init_method=(root / "group").as_uri(),
        rank=rank, world_size=len(devices), device_id=torch.device("npu", devices[rank]),
    )
    try:
        group = ExpertGroup(root / "windows")
        try:
            _run(group, rounds, output, prepared, save_outputs)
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
    parser.add_argument("--world-size", type=int, choices=(2, 4, 8), help="Group size for CPU preparation or checks")
    parser.add_argument("--check-limits", action="store_true", help="Also prepare 256-row Verify and 3200-row Prefill")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--save-outputs", type=Path, help="Save each rank's outputs in a new directory for CPU checks")
    split.add_argument("--check-outputs", type=Path, help="Compare all saved ranks against --prepared on the CPU")
    args = parser.parse_args()
    if args.check_limits and not args.prepare:
        parser.error("--check-limits is a preparation option")
    if (args.save_outputs or args.check_outputs) and (not args.prepared or args.rounds or args.output):
        parser.error("Separate output collection and comparison require --prepared without timing options")
    if args.check_outputs:
        if not args.world_size:
            parser.error("Provide --world-size when checking outputs")
        for rank in range(args.world_size):
            data = _load(args.prepared, rank, args.world_size)
            outputs = _load(args.check_outputs, rank, args.world_size)
            _validate(data, outputs)
        print(f"[RUN] PASS Kimi MegaMoE on {args.world_size} ranks")
        raise SystemExit(0)
    if args.prepare:
        if not args.world_size or args.rounds < 0:
            parser.error("Provide --world-size and nonnegative rounds when preparing inputs")
        torch.set_num_threads(2)
        args.prepare.mkdir(parents=True, exist_ok=True)
        for rank in range(args.world_size):
            path = args.prepare / f"rank-{rank}.pt"
            data = _prepare(rank, args.world_size, args.rounds > 0, check_limits=args.check_limits)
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
    if args.save_outputs:
        args.save_outputs.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="kimi-ep-") as directory:
        worker_args = (devices, directory, args.rounds, args.output, args.prepared, args.save_outputs)
        torch.multiprocessing.spawn(_group_worker, nprocs=len(devices), args=worker_args)
