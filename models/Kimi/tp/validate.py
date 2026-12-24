# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check exact two-rank results and folded Kimi traffic on real 950 devices."""
# ci: devices=2
# ci: no-sim

import argparse
import json
from pathlib import Path

import torch

from golden import validate_golden
from models.Kimi.tp.benchmark import measure
from models.Kimi.tp.transport import run_pair


def _case(pair, op, group, rows, width, rounds):
    r = pair.rank
    count = 1 if op in ("gather", "exchange", "all_reduce") else group
    # Each row and source slot has its own fingerprint. Generate expanded
    # inputs on-device so a long context does not need a host weight image.
    gen = torch.Generator().manual_seed(rows * 97 + group * 13 + width)
    data = torch.randn((2, count, min(rows, 37), width), generator=gen).bfloat16()
    other = data[1 - r]
    local = data[r]
    if op == "all_reduce":
        truth = (local.float() + other.float()).bfloat16()
    elif op in ("gather", "exchange"):
        truth = other.expand(group if op == "gather" else 1, -1, -1).clone()
        if op == "gather":
            truth[r] = local[0]
    else:
        truth = other.clone()
        truth[r] = local[r]
        truth[1 - r] = other[r]
        if op == "scatter":
            total = truth[r].float().clone()
            for k in [1 - r, *range(2, group)]:
                total.add_(truth[k].float())
            truth = total.bfloat16().unsqueeze(0)
    copies = (rows + local.size(1) - 1) // local.size(1)
    x = local.to(pair.device).repeat(1, copies, 1)[:, :rows].contiguous()
    if op != "transpose":
        x = x.flatten(0, 1)

    def execute():
        if op in ("exchange", "all_reduce"):
            return getattr(pair, op)(x)
        return getattr(pair, op)(x, group)

    def check(actual):
        pair.check()
        blocks = actual.view(-1, rows, width)
        if blocks.size(0) != truth.size(0):
            raise ValueError(f"Unexpected receive shape {actual.shape}")
        for got, expected in zip(blocks, truth, strict=True):
            if copies == 1:
                validate_golden({"payload": got.cpu()}, {"payload": expected}, atol=0, rtol=0)
            else:
                reference = expected.to(pair.device).repeat(copies, 1)[:rows]
                torch.testing.assert_close(got, reference, rtol=0, atol=0)

    name = f"{op}.tp{group}.m{rows}.n{width}"
    pair.barrier()
    first = execute()
    check(first)
    pair.barrier()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=pair.stream):
        repeated = execute()
    pair.barrier()
    x.neg_()
    graph.replay()
    pair.check()
    if not torch.equal(repeated, -first):
        raise AssertionError(f"{name} did not consume the changed input")
    x.neg_()
    graph.replay()
    pair.check()
    if not torch.equal(repeated.view(torch.int16), first.view(torch.int16)):
        raise AssertionError(f"{name} is not bitwise repeatable")
    del first, repeated, graph
    if not rounds:
        return {}
    actual, result = measure(pair, name, execute, rounds)
    check(actual)
    result["sent_bytes"] = (group - 1) * rows * width * x.element_size()
    result["received_bytes"] = result["sent_bytes"]
    return result


def _run(pair, sizes, rounds, output):
    cases = [(kind, 2, 3, 192) for kind in ("gather", "scatter", "transpose", "exchange", "all_reduce")]
    cases += [("all_reduce", 2, rows, 7168) for rows in sizes]
    cases += [(kind, group, rows, 7168) for group in (8, 16) for rows in sizes for kind in ("gather", "scatter")]
    cases += [("transpose", 16, rows, 768) for rows in sizes]
    results = []
    for kind, group, rows, width in cases:
        data = _case(pair, kind, group, rows, width, rounds if group > 2 else 0)
        if data:
            results.append(data)
    for n in (32, 96, 118272):
        x = torch.full((n,), 1 + pair.rank, dtype=torch.uint8, device=pair.device)
        y = pair.exchange(x)
        pair.check()
        torch.testing.assert_close(y.cpu(), torch.full((n,), 2 - pair.rank, dtype=torch.uint8))
    pair.barrier()
    if pair.rank == 0:
        print(f"PASS {len(cases)} BF16 eager, changed-input and bitwise replay checks, 3 byte exchanges", flush=True)
        if output:
            output.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", "-d")
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 8, 17])
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if opts.rounds < 0 or min(opts.rows) < 1 or max(opts.rows) > 3200:
        parser.error("Expected nonnegative rounds and 1..3200 rows per physical rank")
    window = max(1 << 20, max(opts.rows) * 7168 * 2 * 15)
    run_pair(_run, opts.rows, opts.rounds, opts.output, devices=opts.device, capacity=window)
