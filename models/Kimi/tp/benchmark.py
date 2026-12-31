# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Measure a captured local graph with one timed interval per rank and round."""

import math
from statistics import median

import torch


def summarize(samples):
    if len(samples) != 2 or not samples[0] or len(samples[0]) != len(samples[1]):
        raise ValueError("Expected equal nonempty rank traces")
    if not all(math.isfinite(x) and x > 0.0 for rank in samples for x in rank):
        raise ValueError("Every device interval must be finite and positive")
    critical = [max(x, y) for x, y in zip(*samples, strict=True)]
    return {"us": median(critical), "rank_us": samples, "round_max_us": critical}


def measure(pair, name, run, rounds, *, restore=None, evict_mib=0):
    """Return the live graph output and the slower-rank median with raw samples."""
    if rounds < 1:
        raise ValueError("Provide a positive round count")
    warmup = 10
    gate = torch.zeros(32, dtype=torch.uint8, device=pair.device)
    if evict_mib:
        src = torch.zeros(evict_mib << 19, device=pair.device, dtype=torch.bfloat16)
        dst = torch.empty_like(src)
    pair.barrier()
    if restore:
        restore()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=pair.stream):
        output = run()
    pair.barrier()
    events = []
    for i in range(warmup + rounds):
        if restore:
            restore()
        if evict_mib:
            dst.copy_(src)
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        pair.exchange(gate)
        begin.record(pair.stream)
        graph.replay()
        end.record(pair.stream)
        if i >= warmup:
            events.append((begin, end))
    pair.check()
    timings = [start.elapsed_time(stop) * 1e3 for start, stop in events]
    result = summarize(pair.share("time", timings))
    result.update(case=name, warmup=warmup, rounds=rounds, evict_mib=evict_mib, gate="32-byte pair exchange")
    if pair.rank == 0:
        print(f"{name} P50 {result['us']:.3f} us across {rounds} rounds", flush=True)
    return output, result
