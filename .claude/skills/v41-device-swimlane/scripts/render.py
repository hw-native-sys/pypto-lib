# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Render one validated V4.1 device capture on CPU, after the allocation ends."""

from __future__ import annotations

import argparse
from collections import defaultdict
from html import escape
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

RECORD = "chip_swimlane_records.json"
COLORS = {"aic": "#006f83", "aiv": "#b84f17"}


def read_rank(path, rank):
    from simpler_setup.tools.swimlane_converter import read_perf_data

    data = read_perf_data(path)
    info = data.get("timeline_metadata", {}).get("collection")
    if not info or not info.get("execution_end"):
        raise ValueError(f"Missing device collection metadata in {path}")
    end = info["execution_end"]
    if (data["chip_swimlane_level"] != 1 or not info["processing_complete"] or not info["metadata_complete"]
            or end["status"] or end["dropped_records"] or info.get("not_received_buffers")
            or info.get("unpublished_loss") or info.get("verdict", "published") != "published"
            or info.get("dispatch", {}).get("chip_rank", rank) != rank):
        raise ValueError(f"Incomplete or mismatched rank {rank} capture in {path}")
    lanes = defaultdict(list)
    for row in data["tasks"]:
        kind, core = row["core_type"], row["core_id"]
        start, stop = row["start_time_us"], row["end_time_us"]
        if (kind not in COLORS or type(core) is not int or core < 0
                or not math.isfinite(start) or not math.isfinite(stop) or stop <= start):
            raise ValueError(f"Invalid AICore interval in {path}")
        lanes[kind, core].append((start, stop))
    if not lanes:
        raise ValueError(f"Empty device capture in {path}")
    return lanes


def draw(lanes, title, path):
    """Show active intervals per recorded core ID on a rank-local clock."""
    first = min(a for lane in lanes.values() for a, _ in lane)
    span = max(b for lane in lanes.values() for _, b in lane) - first
    height = 125 + len(lanes) * 13
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="{height}" '
        f'viewBox="0 0 1320 {height}" font-family="sans-serif" fill="#17314a">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="24" y="32" font-size="20" font-weight="bold">{escape(title)}</text>',
        f'<text x="24" y="59" font-size="14">Device span {span / 1000:.3f} ms · '
        'Time from first task (ms) · Diagnostic capture</text>',
    ]
    for tick in range(11):
        x = 88 + tick * 120
        parts.append(f'<path stroke="#dae4ef" d="M{x} 95V{height - 22}"/>')
        parts.append(f'<text x="{x}" y="86" font-size="12" text-anchor="middle">'
                     f'{span * tick / 10000:.3f}</text>')
    for index, ((kind, core), intervals) in enumerate(sorted(lanes.items())):
        y = 103 + 13 * index
        color = COLORS[kind]
        parts.append(f'<text x="22" y="{y + 4}" font-size="11" fill="{color}">{kind.upper()} {core}</text>')
        segments = "".join(f"M{88 + (a - first) * 1200 / span:.3f} {y}H{88 + (b - first) * 1200 / span:.3f}"
                           for a, b in intervals)
        parts.append(f'<path stroke="{color}" stroke-width="9" d="{segments}"/>')
    path.write_text("\n".join([*parts, "</svg>"]) + "\n", encoding="utf-8")
    return span


def render(output, case, devices, raw, *, selected=None, result=None, kernel=None):
    if len(devices) != 8 or len(set(devices)) != 8:
        raise ValueError("Expected eight distinct physical devices")
    spans = []
    records = []
    rows = []
    for rank, device in enumerate(devices):
        folder = raw / f"rank{rank}"
        matches = list(folder.rglob(RECORD))
        if len(matches) != 1:
            raise ValueError(f"Expected one device capture under {folder}, found {len(matches)}")
        source = matches[0]
        records.append(source)
        chart = f"rank{rank}.svg"
        lanes = read_rank(source, rank)
        span = draw(lanes, f"{case} · rank {rank} · device {device}", output / chart)
        spans.append(span)
        if raw.parent == output:
            local = source.relative_to(output)
        else:
            local = Path("raw") / folder.name / source.relative_to(folder)
            (output / local).parent.mkdir(parents=True)
            shutil.copyfile(source, output / local)
        rows.append(f"| {rank} | {device} | {span / 1000:.3f} | [SVG]({chart}) · [Records]({local}) |")

    trace = output / "device.perfetto.json"
    if selected is None:
        selected = spans.index(min(spans))
        deps = list((raw / f"rank{selected}").rglob("deps.json"))
        cmd = [sys.executable, "-m", "simpler_setup.tools.swimlane_converter",
               str(records[selected]), "-o", str(trace)]
        if kernel:
            cmd.extend(["-k", kernel])
        if len(deps) == 1:
            cmd.extend(["--deps-json", str(deps[0])])
        subprocess.run(cmd, check=True)
        note = f"First post-warmup step · shortest span on rank {selected} · [Suite validation]({result})"
    else:
        note = f"Median of the round maxima · maximum span on rank {selected}"
    with trace.open(encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    if not any(e.get("ph") == "X" and e.get("dur", 0) > 0 and "taskId" in e.get("args", {}) for e in events):
        raise ValueError(f"No device task intervals in {trace}")
    report = [
        f"# Device swimlane · {case}", "", note, "",
        "Level 1 · AIC and AIV tasks · Labels use the recorded core IDs. Each rank starts at its first task. "
        "Exclude diagnostic timings from benchmark comparisons.", "",
        f"![Device swimlane](rank{selected}.svg)", "",
        f"[Perfetto trace for rank {selected}](device.perfetto.json)", "",
        "| Rank | Device | Span (ms) | Files |", "|---:|---:|---:|---|", *rows, "",
    ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(output / "report.md")


def prefill(work, tokens, output):
    from scripts.v41_prefill_eval import compare, provision

    directory = provision.case_dir(work, tokens)
    if tokens not in compare.SIZES or not compare.completed(directory):
        raise ValueError(f"Expected a completed PyPTO replay at {directory}")
    devices = [int(n) for n in (directory / "allocated-devices").read_text().split(",")]
    _, step, rank = compare.select_sample(compare.pto_trace(directory))
    _, runs = compare.pto_runs(directory)
    output.mkdir(parents=True, exist_ok=False)
    # Keep the suite's pairing of timing and dependency passes. Write only to the new output.
    with patch.object(compare, "ROOT", output):
        trace = compare.export_swimlane(directory, tokens, step, rank)
    trace.replace(output / "device.perfetto.json")
    case = f"PyPTO prefill · EP8 · {tokens} tokens per card · round {step + 1}"
    render(output, case, devices, runs[step + 1], selected=rank)


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the suite capture checks")
    os.umask(0o077)
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="suite", required=True)
    decode = commands.add_parser("decode")
    decode.add_argument("output", type=Path, help="Completed capture.py output")
    replay = commands.add_parser("prefill")
    replay.add_argument("work", type=Path, help="Original prefill --workdir with retained DFX")
    replay.add_argument("tokens", type=int, help="New tokens per rank")
    replay.add_argument("output", type=Path, help="New private directory")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.suite == "prefill":
        prefill(args.work.resolve(), args.tokens, output)
    else:
        info = json.loads((output / "capture.json").read_text())
        render(output, info["case"], info["devices"], output / "raw",
               result=info["result"], kernel=info["kernel"])


if __name__ == "__main__":
    main()
