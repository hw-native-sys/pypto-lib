# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Summarize the five matched eight-rank Prefill captures."""

import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile

from simpler_setup.tools import swimlane_converter

ROOT = Path(__file__).resolve().parent
SIZES = (2048, 4096, 8192, 16384, 32768)


@contextmanager
def atomic_text(path):
    """Publish each completed CSV or cache entry without truncating an earlier result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", newline="", dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            yield stream
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fingerprint(paths):
    stamps = []
    for path in [Path(__file__), Path(swimlane_converter.__file__), *paths]:
        stat = path.stat()
        stamps.append([str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])
    return stamps


def cached_result(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def di_trace(directory, rank):
    trace = directory / f"prefill-rank{rank}.json"
    event_data = json.loads(trace.read_text(), parse_float=Decimal)
    events = event_data["traceEvents"] if isinstance(event_data, dict) else event_data
    timed = [
        (e, Decimal(e["ts"]), Decimal(e["dur"]))
        for e in events
        if e.get("ph") == "X" and "ts" in e and "dur" in e
    ]
    windows = sorted(
        (ts, ts + dur) for e, ts, dur in timed if e["name"] == "deepinfer:synthetic_prefill_step"
    )
    assert len(windows) == 5, (trace, windows)
    device = [
        (ts, ts + dur)
        for e, ts, dur in timed
        if (e.get("args") or {}).get("Task Type", "").startswith("KERNEL")
    ]
    spans = []
    for begin, end in windows:
        kernels = [(a, b) for a, b in device if begin <= a <= b <= end]
        assert kernels, (trace, begin, end)
        spans.append(float(max(b for _, b in kernels) - min(a for a, _ in kernels)) / 1000)
    return spans


def pto_runs(directory):
    artifact = Path((directory / "build-dir").read_text().strip())
    roots = sorted(
        run
        for run in (artifact / "dfx_outputs").glob("session-*/run-*")
        if list((run / "rank0").rglob("chip_swimlane_records.json"))
    )
    assert len(roots) == 6 and len({root.parent for root in roots}) == 1, (artifact, roots)
    return artifact, roots


def pto_records(directory):
    _, roots = pto_runs(directory)
    captures = []
    for root in roots[1:]:
        for rank in range(8):
            (records,) = (root / f"rank{rank}").rglob("chip_swimlane_records.json")
            captures.append((rank, records))
    return captures


def pto_span(capture):
    rank, records = capture
    data = swimlane_converter.read_perf_data(records)
    info = data["timeline_metadata"]["collection"]
    assert info["processing_complete"] and info["metadata_complete"], records
    assert info["execution_end"]["dropped_records"] == info["execution_end"]["status"] == 0, records
    rows = data["tasks"]
    assert rows, records
    first = min(x["start_time_us"] for x in rows)
    last = max(x["end_time_us"] for x in rows)
    return rank, (last - first) / 1000


def pto_trace(directory, captures=None):
    log = (directory / "task.log").read_text()
    assert log.count("l3_swimlane_pass=timing event=end") == 6
    assert log.count("[INPUT] restored all active cache slots") == 12
    assert "[FWD] Aligned output sanity checks passed." in log
    totals = defaultdict(list)
    if captures is None:
        captures = pto_records(directory)
    # Preserve per-round order when reducing the independent device files.
    with ProcessPoolExecutor(max_workers=6) as pool:
        for rank, span in pool.map(pto_span, captures):
            totals[rank].append(span)
    return totals


def measurements(engine, directory):
    """Keep only eight by five spans per successful capture, keyed by all timing inputs."""
    cache = ROOT / ".comparison-cache" / f"{directory.name}.json"
    files = [directory / "task-status", directory / "task-id"]
    task = (directory / "task-id").read_text().strip()
    if engine == "DeepInfer":
        files.extend(directory / f"prefill-rank{rank}.json" for rank in range(8))
    else:
        captures = pto_records(directory)
        files.extend([directory / "build-dir", directory / "task.log"])
        files.extend(records for _, records in captures)
    stamps = fingerprint(files)
    saved = cached_result(cache)
    if saved.get("inputs") == stamps and saved.get("task") == task:
        ranks = {int(k): v for k, v in saved["ranks"].items()}
    else:
        if engine == "DeepInfer":
            ranks = {rank: di_trace(directory, rank) for rank in range(8)}
        else:
            ranks = pto_trace(directory, captures)
        if stamps != fingerprint(files) or (directory / "task-id").read_text().strip() != task:
            raise RuntimeError(f"Capture changed during analysis: {directory}")
        with atomic_text(cache) as stream:
            json.dump({"task": task, "inputs": stamps, "ranks": ranks}, stream)
    assert set(ranks) == set(range(8)), directory
    assert all(len(row) == 5 and all(math.isfinite(x) and x > 0 for x in row) for row in ranks.values()), (
        directory
    )
    return ranks


def select_sample(ranks):
    peaks = []
    for step in range(5):
        rank = max(ranks, key=lambda r: ranks[r][step])
        peaks.append((ranks[rank][step], step, rank))
    return sorted(peaks)[2]


def export_swimlane(directory, extent, step, rank):
    from pypto.runtime.distributed_runner import _pair_rank_captures

    artifact, roots = pto_runs(directory)
    folder = roots[step + 1] / f"rank{rank}"
    (records,) = folder.rglob("chip_swimlane_records.json")
    timing = next(p for p in records.parents if p.parent == folder)
    graph_dir = _pair_rank_captures(folder).get(timing, timing)
    deps = list(graph_dir.rglob("deps.json"))
    maps = list(timing.glob("name_map*.json"))
    (program,) = (artifact / "next_levels").glob("*/kernel_config.py")
    output = ROOT / "swimlanes" / f"pypto-{extent}-round{step + 1}-rank{rank}.json"
    output.parent.mkdir(exist_ok=True)
    cache = ROOT / ".comparison-cache" / output.name
    files = [records, program, *deps, *maps]
    stamps = fingerprint(files)
    saved = cached_result(cache)
    if not output.is_file() or saved.get("inputs") != stamps or saved.get("output") != fingerprint([output]):
        cmd = [
            sys.executable,
            "-m",
            "simpler_setup.tools.swimlane_converter",
            str(records),
            "-k",
            str(program),
            "-o",
            str(output),
        ]
        if len(deps) == 1:
            cmd.extend(["--deps-json", str(deps[0])])
        if len(maps) == 1:
            cmd.extend(["--func-names", str(maps[0])])
        # The converter publishes JSON atomically. Do not reuse an export
        # after a rerun selected the same rank/step from another capture.
        subprocess.run(cmd, check=True)
        assert output.stat().st_size > 1024
        if stamps != fingerprint(files):
            raise RuntimeError(f"Capture changed during conversion: {directory}")
        with atomic_text(cache) as stream:
            json.dump({"inputs": stamps, "output": fingerprint([output])}, stream)
    assert output.stat().st_size > 1024
    return output


def completed(directory):
    status = directory / "task-status"
    return status.is_file() and status.read_text().strip() == "completed (exit=0)"


def main():
    with (
        atomic_text(ROOT / "real-comparison.csv") as summary,
        atomic_text(ROOT / "real-samples.csv") as samples,
        atomic_text(ROOT / "real-swimlanes.csv") as swimlanes,
    ):
        main = csv.writer(summary, lineterminator="\n")
        per = csv.writer(samples, lineterminator="\n")
        selected = csv.writer(swimlanes, lineterminator="\n")
        selected.writerow(
            ["tokens_per_rank", "engine", "median_round", "max_rank", "device_span_ms", "trace_path"]
        )
        main.writerow(
            [
                "tokens_per_rank",
                "dflash",
                "deepinfer_max_rank_median_ms",
                "pypto_max_rank_median_ms",
                "pypto_delta_pct",
                "status",
            ]
        )
        per.writerow(["tokens_per_rank", "engine", "round", "rank", "device_span_ms"])
        for n in SIZES:
            di = ROOT / "real-di" / f"real-{n}"
            pto = ROOT / ("pypto-real-4k" if n == 4096 else f"pypto-real-{n}")
            result = []
            for engine, path in (("DeepInfer", di), ("PyPTO", pto)):
                if not completed(path):
                    result.append(None)
                    continue
                ranks = measurements(engine, path)
                for rank, rank_samples in ranks.items():
                    for sample, ms in enumerate(rank_samples, 1):
                        per.writerow([n, engine, sample, rank, f"{ms:.6f}"])
                duration, step, rank = select_sample(ranks)
                result.append(duration)
                if engine == "DeepInfer":
                    trace = path / f"prefill-rank{rank}.json"
                else:
                    trace = export_swimlane(path, n, step, rank)
                selected.writerow([n, engine, step + 1, rank, f"{duration:.6f}", trace])
            di_ms, pto_ms = result
            delta = 100 * (pto_ms / di_ms - 1) if di_ms is not None and pto_ms is not None else None
            main.writerow(
                [
                    n,
                    n <= 8192,
                    *[f"{v:.6f}" if v is not None else "" for v in (*result, delta)],
                    "matched" if delta is not None else "incomplete",
                ]
            )


if __name__ == "__main__":
    main()
