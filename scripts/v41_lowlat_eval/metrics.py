# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-step A5 timings for one request shared by a tensor-parallel group."""

from contextlib import contextmanager
import math
import os
from pathlib import Path
import re
from statistics import median, quantiles

_METRICS = ("aicore_wall_us", "device_wall_us")
_TP_SIZES = (2, 4, 8)


@contextmanager
def capture_trace(path: Path):
    """Capture native stderr around worker creation, all steps and worker shutdown."""
    from pypto.runtime.bench import _STRACE_LOG_LEVEL
    from scripts.v41_dspark_eval.host_log import timing_log
    from pypto.runtime.log_config import configure_log, current_level

    path.parent.mkdir(parents=True, exist_ok=True)
    level = current_level()
    key = "SIMPLER_DEVICE_STRACE_ENABLE"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        configure_log(_STRACE_LOG_LEVEL)
        with timing_log(path):
            yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
        configure_log(level)


def _ordered_pids(text: str, devices: tuple[int, ...], pids: set[int]) -> list[int]:
    """Map measured worker PIDs to the caller's device order, independent of fork order."""
    mapping = {}
    for pid, device in re.findall(r"\[chip_process\s+pid=(\d+)\s+dev=(\d+)\]", text):
        pid, device = int(pid), int(device)
        if pid in pids and mapping.setdefault(pid, device) != device:
            raise ValueError(f"Chip process {pid} reported two device IDs")
    if len(pids) != len(devices) or set(mapping.values()) != set(devices):
        raise ValueError(f"Expected one measured chip process per device {devices}, found {mapping}")
    by_device = {device: pid for pid, device in mapping.items()}
    return [by_device[device] for device in devices]


def _valid_duration(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def parse_trace(path: Path, devices: tuple[int, ...], warmup: int, rounds: int) -> dict[str, list[list[float]]]:
    """Return both wall times in microseconds, indexed by measured step and logical rank."""
    from pypto.runtime.bench import _parse_stats_from_strace

    if len(devices) not in _TP_SIZES or len(set(devices)) != len(devices) or min(devices) < 0:
        raise ValueError("Expected 2, 4 or 8 distinct nonnegative device IDs")
    if warmup < 0 or rounds < 1:
        raise ValueError("Expected nonnegative warmup and positive measured rounds")
    text = path.read_text(encoding="utf-8", errors="replace")
    stats = _parse_stats_from_strace(text, warmup=warmup, rounds=rounds, distributed=True)
    measured = stats.rounds_dispatches
    if (len(measured) != rounds or stats.warmup != warmup or stats.fallback_flattened
            or stats.unstable_dispatch_slots):
        raise ValueError(f"Cannot align {rounds} measured rounds after {warmup} warmups in {path}")

    pids = set(measured[0])
    ordered = _ordered_pids(text, devices, pids)
    samples = {name: [[] for _ in measured] for name in _METRICS}
    for step, dispatches in enumerate(measured):
        if set(dispatches) != pids or any(len(calls) != 1 for calls in dispatches.values()):
            raise ValueError(f"Expected one decode invocation per rank at measured step {step}")
        for rank, pid in enumerate(ordered):
            invocation = dispatches[pid][0]
            for metric in _METRICS:
                suffix = "." + metric.removesuffix("_us")
                durations = [span.dur_us for span in invocation.spans if span.name.endswith(suffix)]
                if len(durations) != 1 or not _valid_duration(durations[0]):
                    raise ValueError(f"Expected one positive {metric} span at step {step}, rank {rank}")
                samples[metric][step].append(durations[0])
    return samples


def summarize(samples: dict, counts: list[int]) -> dict:
    """Aggregate per-step rank maxima. Count each accepted token once for the entire TP group."""
    if not counts or any(type(count) is not int or not 1 <= count <= 6 for count in counts):
        raise ValueError("Each measured step must accept 1 to 6 tokens")
    total_tokens = sum(counts)
    result = {
        "rounds": len(counts),
        "accepted_tokens": total_tokens,
        "mean_accepted": total_tokens / len(counts),
    }
    ranks = None
    for metric in _METRICS:
        rows = samples.get(metric)
        if not rows or len(rows) != len(counts):
            raise ValueError(f"Expected one {metric} sample per measured step")
        if ranks is None:
            ranks = len(rows[0])
        if ranks not in _TP_SIZES or any(len(row) != ranks for row in rows):
            raise ValueError(f"Inconsistent or unsupported TP size for {metric}")
        if not all(_valid_duration(value) for row in rows for value in row):
            raise ValueError(f"Invalid {metric} duration")
        medians = [median(col) / 1000 for col in zip(*rows, strict=True)]
        steps = [max(row) / 1000 for row in rows]
        total_ms = math.fsum(steps)
        percentiles = quantiles(steps, n=100, method="inclusive") if len(steps) > 1 else steps * 99
        result[metric] = {
            "p50_ms": median(steps),
            "p90_ms": percentiles[89],
            "p99_ms": percentiles[98],
            "mean_ms": total_ms / len(steps),
            "fastest_rank": medians.index(min(medians)),
            "fastest_rank_median_ms": min(medians),
            "per_rank_median_ms": medians,
            "tpot_ms": total_ms / total_tokens,
            "tokens_per_second": 1000 * total_tokens / total_ms,
        }
    return result


def attach_samples(records: list[dict], samples: dict) -> None:
    """Split one trace by request and discard each request's own warmup."""
    total = sum(row["warmup"] + row["rounds"] for row in records)
    if not records or any(len(samples[metric]) != total for metric in _METRICS):
        raise ValueError("Trace length does not match the prepared requests")
    offset = 0
    for row in records:
        start = offset + row["warmup"]
        offset = start + row["rounds"]
        row["samples"] = {metric: samples[metric][start:offset] for metric in _METRICS}
