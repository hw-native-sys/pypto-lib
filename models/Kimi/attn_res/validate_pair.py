# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare on CPU, replay AttnRes on an Ascend 950 pair, then validate on CPU."""

import argparse
import json
from pathlib import Path

import torch

from .config import HIDDEN_SIZE as D, HISTORY_CAPACITY, SLOTS_PER_BLOCK, TOTAL_SLOTS

# One-based history depths for the standalone middle block and the tail.
DEPTHS = (4, HISTORY_CAPACITY)


def _live_inputs(root, embedding):
    # Unit-magnitude rows stay exact after BF16 normalization. The two
    # synthetic sublayers below return twice the input and its negative.
    entry = torch.where(embedding < 0, -1.0, 1.0).bfloat16()
    torch.save((entry, torch.zeros(2, D), torch.ones(2, D, dtype=torch.bfloat16)), root / "live.pt")


def _save_case(root, rows, rank):
    from golden import TensorSpec

    from .forward import build_specs, golden_forward

    # Replicate weights. Each rank has its own local token shard.
    specs = build_specs(rows, poison_history=True)
    # Replay the full-forward slot 80 regression on the first two-token shard.
    seed = 83 if (rows, rank) == (2, 0) else 131 + rank
    local = {s.name: s for s in build_specs(rows, seed=seed)}
    values = {}
    for spec in specs:
        if spec.name in ("embedding", "deltas"):
            spec = local[spec.name]
        values[spec.name] = spec.create_tensor() if isinstance(spec, TensorSpec) else spec.to_python()
    inputs = ("embedding", "queries", "deltas", "gammas", "output_query", "output_gamma")
    torch.save({k: values[k] for k in inputs}, root / "inputs.pt")
    if rows == 8:
        _live_inputs(root, values["embedding"])
    golden_forward(values)
    outputs = ("history", "y", "carry", "mixture", "output")
    torch.save({k: values[k] for k in outputs}, root / "golden.pt")
    print(f"Prepared rank {rank} T={rows}", flush=True)


def _prepare(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    for t in rows:
        for rank in range(2):
            case = root / f"t{t}_r{rank}"
            case.mkdir(exist_ok=True)
            _save_case(case, t, rank)
    (root / "rows.json").write_text(json.dumps(rows))


def _block(op, inputs, depth, *, append):
    start = (depth - 1) * SLOTS_PER_BLOCK
    stop = min(start + SLOTS_PER_BLOCK, TOTAL_SLOTS)
    queries = inputs["queries"][start:stop]
    gammas = inputs["gammas"][start:stop]
    y = [op.prepare(queries, gammas, depth)]
    for slot in range(1, stop - start):
        y.append(op.update(inputs["deltas"][start + slot - 1], slot))
    return y, op.end(inputs["deltas"][stop - 1], append=append)


def _forward(op, inputs):
    op.append_history(inputs["embedding"])
    y = []
    for depth in range(1, HISTORY_CAPACITY + 1):
        slots, carry = _block(op, inputs, depth, append=depth < HISTORY_CAPACITY)
        y.extend(slots)
    mixture, output = op.output(carry, inputs["output_query"], inputs["output_gamma"])
    return dict(y=y, history=op.history, carry=carry, mixture=mixture, output=output)


def _snapshot(result, path):
    cpu = {k: v.cpu() for k, v in result.items() if k != "y"}
    cpu["y"] = torch.stack(result["y"]).cpu()
    torch.save(cpu, path)


def _time(pair, graph, rounds):
    # Same 32-byte start gate as Kimi TP. Neither the gate nor D2H is in the interval.
    gate = torch.zeros(32, dtype=torch.uint8, device=pair.device)
    events = []
    pair.barrier()
    for i in range(10 + rounds):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        pair.exchange(gate)
        start.record(pair.stream)
        graph.replay()
        end.record(pair.stream)
        if i >= 10:
            events.append((start, end))
    pair.check()
    return [start.elapsed_time(end) * 1000 for start, end in events]


def _live_deltas(op, entry, queries, gammas):
    # A single-slot exit feeds a two-slot block. Torch operations produce
    # both deltas on the same stream between the CCE launches.
    op.append_history(entry)
    x = op.prepare(queries[:1], gammas[:1], 1)
    op.end(x, append=True)
    x = op.prepare(queries, gammas, 2)
    y = op.update(x + x, slot=1)
    carry = op.end(-y)
    return x, y, carry


def _capture_live(op, case):
    inputs = torch.load(case / "live.pt", map_location="cpu", weights_only=True)
    tensors = [x.to(op.device) for x in inputs]
    _live_deltas(op, *tensors)
    op.stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=op.stream):
        outputs = _live_deltas(op, *tensors)
    graph.replay()
    torch.save(torch.stack(outputs).cpu(), case / "live_result.pt")


def _case(pair, root, rows, rounds):
    from .torch_api import AttnRes

    case = root / f"t{rows}_r{pair.rank}"
    cpu = torch.load(case / "inputs.pt", map_location="cpu", mmap=True, weights_only=True)
    inputs = {k: v.to(pair.device) for k, v in cpu.items()}
    history = torch.full((rows, HISTORY_CAPACITY, D), torch.nan, dtype=torch.float32, device=pair.device)
    op = AttnRes(history)
    if rows == 8:
        _capture_live(op, case)
        history.fill_(torch.nan)
    eager = _forward(op, inputs)
    if rows == 8:
        _snapshot(eager, case / "eager.pt")
    del eager
    pair.barrier()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=pair.stream):
        result = _forward(op, inputs)
    if rows == 8:
        peer = root / f"t{rows}_r{1 - pair.rank}"
        other = torch.load(peer / "inputs.pt", map_location="cpu", mmap=True, weights_only=True)
        for key in ("embedding", "deltas"):
            inputs[key].copy_(other[key])
        graph.replay()
        _snapshot(result, case / "changed.pt")
        for key in ("embedding", "deltas"):
            inputs[key].copy_(cpu[key])
    graph.replay()
    if rounds:
        times = {"forward": _time(pair, graph, rounds)}
    _snapshot(result, case / "replay.pt")
    if rounds:
        # The full forward populated every history entry. The standalone
        # blocks only read their valid prefix and leave the history intact.
        for depth in DEPTHS:
            block = torch.npu.NPUGraph()
            with torch.npu.graph(block, stream=pair.stream):
                y, carry = _block(op, inputs, depth, append=False)
            name = f"block{depth}"
            times[name] = _time(pair, block, rounds)
            _snapshot(dict(y=y, carry=carry), case / f"{name}.pt")
        (case / "events.json").write_text(json.dumps(dict(device=pair.device.index, us=times)))
    pair.check()
    print(f"Captured rank {pair.rank} T={rows} rounds={rounds}", flush=True)


def _worker(pair, root, rows, rounds):
    for t in rows:
        _case(pair, root, t, rounds)


def _check(root, rows, rounds):
    from golden import ratio_allclose, validate_golden

    from .block import compare_slots

    rounded = ratio_allclose(atol=0, rtol=1e-3, max_error_ratio=0.001)
    compare = {"y": compare_slots, "mixture": rounded, "output": rounded}

    def read(case, name):
        return torch.load(case / f"{name}.pt", map_location="cpu", mmap=True, weights_only=True)

    reports = {}
    for t in rows:
        events = []
        for rank in range(2):
            case = root / f"t{t}_r{rank}"
            actual = read(case, "replay")
            expected = read(case, "golden")
            validate_golden(actual, expected, rtol=0, atol=0, compare_fn=compare)
            if t == 8:
                entry, _, _ = read(case, "live")
                torch.testing.assert_close(read(case, "live_result"), entry.expand(3, -1, -1), rtol=0, atol=0)
                validate_golden(actual, read(case, "eager"), rtol=0, atol=0)
                other = root / f"t{t}_r{1 - rank}"
                validate_golden(read(case, "changed"), read(other, "golden"), rtol=0, atol=0, compare_fn=compare)
            if rounds:
                trace = json.loads((case / "events.json").read_text())
                for depth in DEPTHS:
                    start = (depth - 1) * SLOTS_PER_BLOCK
                    target = expected["y"][start:start + SLOTS_PER_BLOCK]
                    exit_row = expected["history"][:, depth] if depth < HISTORY_CAPACITY else expected["carry"]
                    block_ref = dict(y=target, carry=exit_row.bfloat16())
                    validate_golden(read(case, f"block{depth}"), block_ref, rtol=0, atol=0, compare_fn=compare)
                events.append(trace)
            print(f"PASS rank {rank} T={t}, {TOTAL_SLOTS} slots and final outputs", flush=True)
        if rounds:
            from models.Kimi.tp.benchmark import summarize

            ids = [e["device"] for e in events]
            if ids[0] == ids[1]:
                raise ValueError("Expected distinct physical devices")
            reports[t] = dict(devices=ids, warmup=10, rounds=rounds)
            for name in ["forward", *(f"block{depth}" for depth in DEPTHS)]:
                series = [e["us"][name] for e in events]
                if any(len(values) != rounds for values in series):
                    raise ValueError(f"Expected {rounds} device intervals on both ranks for {name}")
                stats = summarize(series)
                reports[t][name] = stats
                print(f"T={t} {name} devices={ids} median of per-round maxima {stats['us']:.3f} us")
    if reports:
        (root / "results.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "device", "check"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[8])
    parser.add_argument("--device", help="Pair of assigned Ascend 950 devices")
    parser.add_argument("--rounds", type=int, default=0)
    args = parser.parse_args()
    if args.rounds < 0 or min(args.rows) < 1 or max(args.rows) > 3200:
        parser.error("Expected nonnegative rounds and 1..3200 local rows")
    if args.phase == "prepare":
        _prepare(args.data, args.rows)
    elif not set(args.rows) <= set(json.loads((args.data / "rows.json").read_text())):
        parser.error("Prepare the requested token counts on CPU first")
    elif args.phase == "device":
        from models.Kimi.tp.transport import run_pair

        run_pair(_worker, args.data, args.rows, args.rounds, devices=args.device)
    else:
        _check(args.data, args.rows, args.rounds)
