# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare a CPU fixture, run all eight ranks, then check saved outputs on the host."""
# ci: devices=8
# ci: no-sim

import argparse
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

from golden import validate_golden
from models.Kimi.megamoe.packing import ExpertMatrices
from models.kimi_k3_2_flash.mega_moe.config import LOCAL, ROUTED, WORLD
from models.kimi_k3_2_flash.mega_moe.layer import MegaMoE, Projection, Weights
from models.kimi_k3_2_flash.mega_moe.reference import prepare


def load_fixture(directory, rank):
    data = torch.load(directory / f"rank-{rank}.pt", weights_only=True, mmap=True)
    if data["rank"] != rank:
        raise ValueError("Incorrect local fixture")
    return data


def load_experts(directory, rank, device):
    weights = torch.load(directory / f"experts-{rank}.pt", weights_only=True, mmap=True)
    return ExpertMatrices(*(t.to(device) for t in weights))


def load_weights(data, experts, latent_mx, shared_mx, device):
    matrices = data["latent"][latent_mx] + data["shared"][shared_mx]
    dense = [Projection(x.to(device), None if s is None else s.to(device)) for x, s in matrices]
    return Weights(data["router"].to(device), data["bias"].to(device), data["norm"].to(device), *dense, experts)


def check(data, name, shared_mx, actual):
    """Check the slot probabilities, the fixed-route entry and every output channel."""
    idx, prob, expected = data["expected"][name]
    got, scores, result, fixed = actual
    rows = result.size(0)
    idx, prob, expected = idx[:rows], prob[:rows], expected[shared_mx][:rows]
    if result.shape != expected.shape or result.dtype != expected.dtype or not rows:
        raise AssertionError("Incorrect MegaMoE output layout")
    if got.shape != idx.shape or scores.shape != prob.shape or got.dtype != idx.dtype or scores.dtype != prob.dtype:
        raise AssertionError("Incorrect Top-16 layout")
    if name in ("mx", "bf"):
        got, order = got.sort(dim=1)
        idx, permutation = idx.sort(dim=1)
        scores = scores.gather(1, order)
        prob = prob.gather(1, permutation)
    if result.shape != fixed.shape or result.dtype != fixed.dtype:
        raise AssertionError("Incorrect fixed-route output layout")
    validate_golden(
        {"ids": got, "probability": scores, "delta": result.view(torch.int16)},
        {"ids": idx, "probability": prob, "delta": fixed.view(torch.int16)},
        rtol=0, atol=2e-6,
    )
    error = (result.float() - expected.float()).norm() / expected.float().norm().clamp_min(1.0e-8)
    if not torch.isfinite(error) or error >= 0.01:
        raise AssertionError(f"Rank {data['rank']} {name} T={rows} relative L2 {float(error):.6g} exceeds 1%")
    return float(error)


def execute(group, directory, output):
    device = group.device
    data = load_fixture(directory, group.rank)
    experts = load_experts(directory, group.rank, device)
    x = data["x"].to(device)
    results = {}
    for name in ("mx", "bf", "even", "hot"):
        for shared_mx in ((False, True) if name in ("mx", "bf") else (False,)):
            weights = load_weights(data, experts, name != "bf", shared_mx, device)
            op = MegaMoE(group, weights, eplb_mode="eplb" if name == "even" else "no_eplb")
            idx, prob, _ = data["expected"][name]
            for rows in sorted({4, len(idx)}) if name in ("mx", "bf") else (len(idx),):
                # Loading shards and copying earlier outputs take different
                # times on each host process. Align before using the peer windows.
                group.barrier()
                inputs = x[:rows]
                if name == "hot":
                    ids, p = idx.to(device), prob.to(device)
                    y = op.from_routes(inputs, ids, p)
                else:
                    y, ids, p = op.with_routes(inputs)
                fixed = op.from_routes(inputs, ids, p)
                group.check()
                results[name, shared_mx, rows] = (ids.cpu(), p.cpu(), y.cpu(), fixed.cpu())

    # Move every shard to its previous rank. The checkpoint and reference stay in logical order.
    del op, weights, experts
    order = torch.arange(ROUTED, dtype=torch.int32, device="cpu").view(WORLD, LOCAL).roll(-1, dims=0)
    experts = load_experts(directory, (group.rank + 1) % WORLD, device)
    weights = load_weights(data, experts, True, False, device)
    op = MegaMoE(group, weights, expert_order=order)
    group.barrier()
    y, ids, p = op.with_routes(x)
    fixed = op.from_routes(x, ids, p)
    group.check()
    results["placed", False, len(x)] = (ids.cpu(), p.cpu(), y.cpu(), fixed.cpu())
    torch.save(results, output / f"rank-{group.rank}.pt")


def worker(rank, devices, rendezvous, directory, output):
    import torch_npu  # noqa: F401

    from models.Kimi.megamoe.group import ExpertGroup

    torch.set_num_threads(1)
    device = devices[rank]
    torch.npu.set_device(device)
    torch.npu.set_stream(torch.npu.Stream(device=device))
    dist.init_process_group("hccl", init_method=(rendezvous / "hccl").as_uri(), rank=rank, world_size=WORLD,
                            device_id=torch.device("npu", device))
    try:
        group = ExpertGroup(rendezvous / "windows")
        try:
            execute(group, directory, output)
        finally:
            group.close()
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=32, help="Local tokens for --prepare (4..512, step 4)")
    parser.add_argument("--output", type=Path)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--prepare", action="store_true")
    choice.add_argument("--devices")
    choice.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.fixture, args.rows)
        return
    if args.output is None:
        parser.error("Device and check modes require --output")
    if args.check:
        errors = []
        for rank in range(WORLD):
            data = load_fixture(args.fixture, rank)
            outputs = torch.load(args.output / f"rank-{rank}.pt", weights_only=True)
            cases = {(n, m, t) for n in ("mx", "bf") for m in (False, True) for t in (4, len(data["x"]))}
            cases.update((n, False, len(data["expected"][n][0])) for n in ("even", "hot"))
            cases.add(("placed", False, len(data["x"])))
            if set(outputs) != cases:
                raise AssertionError(f"Missing or unexpected cases on rank {rank}")
            for (name, mx, rows), result in outputs.items():
                if result[2].size(0) != rows:
                    raise AssertionError("Wrong number of local tokens")
                if name == "placed":
                    original = outputs["mx", mx, rows]
                    for actual, reference in zip(result, original, strict=True):
                        if not torch.equal(actual.view(torch.uint8), reference.view(torch.uint8)):
                            raise AssertionError("Physical expert order changed a logical result")
                    name = "mx"
                errors.append(check(data, name, mx, result))
        print(f"Validated {len(errors)} rank outputs, worst relative L2 {max(errors):.6g}")
        return
    devices = [int(d) for d in args.devices.split(",")]
    if len(devices) != WORLD or len(set(devices)) != WORLD:
        parser.error("Provide eight distinct devices in group order")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.spawn(worker, args=(devices, Path(tmp), args.fixture, args.output), nprocs=WORLD)


if __name__ == "__main__":
    main()
