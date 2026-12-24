# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Turn one day's verified STRACE captures into private HostTrace files and public swimlanes."""

import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile

from swimlane import render_svg
from trace_data import extract


def export_trace(env, log, dest):
    """Use the Simpler CLI on CPU after releasing the devices. Never reuse an earlier JSON."""
    dest.parent.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "HostTrace.json"
        with dest.with_suffix(".log").open("w") as stream:
            subprocess.run(
                [
                    "bash", "-ec",
                    'source "$1"; unset TASK_DEVICE; '
                    'exec python -B -m simpler_setup.tools.host_trace "$2" --runtime host_build_graph -o "$3"',
                    "export-host", env, log.resolve(), out.resolve(),
                ],
                stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=300,
            )
        # The exporter warns but exits successfully on torn records and
        # log queue drops, including losses outside the five displayed spans.
        warnings = dest.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
        if re.search(r"warning: (?:pid \d+ dropped \d+ host-log record|\d+ of \d+ \[STRACE\] records are incomplete)",
                     warnings):
            raise ValueError(f"Incomplete Simpler Host capture for {log.name}")
        out.replace(dest)
    return json.loads(dest.read_text(encoding="utf-8"))


def _capture(folder, pattern, record):
    files = [p for p in folder.glob(pattern) if p.is_file() and not p.is_symlink()]
    if digest := record.get("trace_sha256"):
        files = [p for p in files if hashlib.sha256(p.read_bytes()).hexdigest() == digest]
    if len(files) != 1:
        raise ValueError(f"Expected exactly one matching trace for {pattern}")
    with files[0].open("rb") as stream:
        if any(b"WARNING: host-log flush" in line for line in stream):
            raise ValueError("Host log flush failed or timed out")
    return files[0]


def collect(suite, folder, raw, env, samples):
    """Validate the exact measured device walls before associating host events with a case."""
    private = folder / "host-traces"
    if suite == "lowlat":
        log = _capture(folder, "strace.log", raw[0])
        if any(row["devices"] != raw[0]["devices"] or row.get("trace_sha256") != raw[0].get("trace_sha256")
               for row in raw):
            raise ValueError("Mixed TP8 capture or rank order")
        cases = [(f"{r['prompt_tokens'] // 1024}K", r["warmup"], r["samples"]["device_wall_us"]) for r in raw]
        trace = export_trace(env, log, private / "HostTrace-TP8.json")
        return extract(trace, raw[0]["devices"], cases)

    index = {(int(r["per_card"]), int(r["step"]), int(r["rank"])): r for r in samples}
    result = {}
    for row in raw["performance"]["primary"]:
        b = row["per_rank_batch"]
        key = f"B{b}"
        log = _capture(folder, f"tasks/traces-*/b{b}.strace.log", row)
        walls = []
        for step in range(1, row["rounds"] + 1):
            group = [index[b, step, rank] for rank in range(8)]
            if [int(r["device"]) for r in group] != row["devices"]:
                raise ValueError("Unexpected EP64 device order")
            walls.append([float(r["device_wall_us"]) for r in group])
        trace = export_trace(env, log, private / f"HostTrace-{key}.json")
        result.update(extract(trace, row["devices"], [(key, row["warmup"], walls)]))
    return result


def _perfetto(data):
    """Export only numeric relative spans and fixed labels. Original PIDs and attributes stay private."""
    events = []
    for number, step in enumerate(data["steps"], 1):
        for kind, label, track in (
            ("submit", "Submit", 1), ("dispatch", "Dispatch", 2), ("prepare", "Native Prepare", 3),
            ("device", "Device execution", 4), ("complete", "Complete", 5),
        ):
            for rank, (start, end) in enumerate(step[kind]):
                pid = 1 if kind == "submit" else rank + 2
                tid = pid * 10 + track
                if number == 1:
                    if kind == "dispatch" or (kind == "submit" and rank == 0):
                        name = "Host" if kind == "submit" else f"Rank {rank}"
                        events.append(dict(ph="M", name="process_name", pid=pid, tid=tid, args=dict(name=name)))
                    if kind != "submit" or rank == 0:
                        events.append(dict(ph="M", name="thread_name", pid=pid, tid=tid, args=dict(name=label)))
                events.append(dict(ph="X", name=f"{label} {number}", cat=kind, pid=pid, tid=tid,
                                   ts=start, dur=round(end - start, 6)))
        for rank, (dispatch, _) in enumerate(step["dispatch"]):
            submit = step["submit"][0 if len(step["submit"]) == 1 else rank]
            edge = dict(id=(number - 1) * 8 + rank + 1, name="Submit to Dispatch", cat="handoff")
            events.append(dict(**edge, ph="s", pid=1, tid=11, ts=submit[0]))
            events.append(dict(**edge, ph="f", pid=rank + 2, tid=(rank + 2) * 10 + 2, ts=dispatch, bp="e"))
    return json.dumps(dict(traceEvents=events, displayTimeUnit="ms",
                           metadata={"max_placement_uncertainty_us": data["uncertainty_us"]}),
                      allow_nan=False, separators=(",", ":")) + "\n"


def add_swimlanes(files, suite, raw, traces):
    """Build the publication from validated intervals. No arbitrary SVG or trace metadata is copied."""
    high = suite == "throughput"
    entries = raw["performance"]["primary"] if high else raw
    columns = list(csv.DictReader(io.StringIO(files["report.csv"])))
    gaps = io.StringIO()
    writer = csv.writer(gaps, lineterminator="\n")
    writer.writerow(["case", "from_step", "to_step", *[f"r{i}_gap_us" for i in range(8)],
                     "max_gap_us", "next_submit_minus_last_complete_us"])
    summary = ["## Host swimlanes", "",
               "Gap is the median of the largest same-device gap across eight ranks at each step boundary. "
               "The signed Host delta compares the next first Submit start to the previous last Complete end. "
               "Negative values indicate earlier submission. Warmup and transitions between cases are excluded.",
               "", "[Per-rank gaps and Host deltas](host-gaps.csv)", "",
               "| Case | Device gap (ms) | Earlier submits | Max placement uncertainty (µs) | Trace |",
               "|---|---:|---:|---:|---|"]
    figures = []
    for row, (key, data) in zip(entries, traces.items(), strict=True):
        steps, values = data["steps"], data["gaps_us"]
        ahead = 0
        for i, (old, new, gap) in enumerate(zip(steps[:-1], steps[1:], values, strict=True), 1):
            delta = min(s for s, _ in new["submit"]) - max(e for _, e in old["complete"])
            ahead += int(delta < 0)
            writer.writerow([key, i, i + 1, *gap, max(gap), round(delta, 6)])
        stem = "host-" + key.lower()
        files[stem + ".svg"] = render_svg(key, steps, data["gap_ms"], data["uncertainty_us"])
        files[stem + ".json"] = _perfetto(data)
        row.update(device_gap_ms=data["gap_ms"], max_device_gap_ms=max(max(gap) for gap in values) / 1000,
                   host_swimlane=stem + ".svg",
                   early_submits=ahead, step_boundaries=len(values))
        summary.append(f"| {key} | {data['gap_ms']:.4f} | {ahead}/{len(values)} | "
                       f"{data['uncertainty_us']:.3f} | [SVG]({stem}.svg) · [Perfetto JSON]({stem}.json) |")
        figures.extend(["", f"### {key}", "", f"![{key} Host swimlane]({stem}.svg)"])
    for item in columns:
        key = f"B{int(item['per_rank_batch'])}" if high else f"{int(item['prompt_tokens']) // 1024}K"
        item.update(device_gap_ms=traces[key]["gap_ms"], host_swimlane=f"host-{key.lower()}.svg")
    table = io.StringIO()
    csv_out = csv.DictWriter(table, fieldnames=list(columns[0]), lineterminator="\n")
    csv_out.writeheader()
    csv_out.writerows(columns)
    files["report.csv"] = table.getvalue()
    files["host-gaps.csv"] = gaps.getvalue()
    title, _, body = files["report.md"].partition("\n")
    files["report.md"] = "\n".join([title, "", *summary, "", body.rstrip(), *figures, ""])
    return [(entry["device_gap_ms"], entry["early_submits"], entry["step_boundaries"]) for entry in entries]
