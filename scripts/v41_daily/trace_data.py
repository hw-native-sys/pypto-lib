# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate a Simpler HostTrace export and project measured decode steps onto a relative timeline."""

from collections import defaultdict
import math
from statistics import median


RANKS = 8
WALL = "chip.run.runner_run.device_wall"
PREPARE = "chip.run.bind"
NATIVE = ("os_pid", "host_invocation", "run_id", "dispatch_id", "slot_id", "generation")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _unique(rows, field, *, attr=False):
    index = {(row["args"] if attr else row)[field]: row for row in rows}
    _check(len(index) == len(rows), f"Duplicate HostTrace {field}")
    return index


def _timelines(meta, devices, count):
    """Validate the exporter's per-chip clock domain, including runs discarded as warmup."""
    chips = _unique(meta["chip_execution"]["devices"], "device_id")
    _check(len(chips) == RANKS and set(chips) == set(devices), "Unexpected HostTrace device set")
    runs, pids, uncertainty = [], [], 0
    for device in devices:
        chip = chips[device]
        rows = chip["instances"]
        _check(len(rows) == count, "Incomplete device timeline")
        ids = [r["run_id"] for r in rows]
        _check(ids == sorted(set(ids)) and (not runs or ids == runs), "Unaligned run IDs")
        runs = ids
        pids.append(rows[0]["os_pid"])
        hz = chip["counter_frequency_hz"]
        width = chip["host_anchor_max_ns"] - chip["host_anchor_min_ns"]
        _check(type(hz) is int and hz > 0 and type(width) is int and width >= 0
               and width == chip["placement_uncertainty_ns"],
               "Invalid device clock or Host placement bounds")
        uncertainty = max(uncertainty, width)
        last = None
        for row in rows:
            start, end = row["start_cycle"], row["end_cycle"]
            _check(all(type(row[k]) is int for k in (*NATIVE, "start_cycle", "end_cycle", "device_wall_ns"))
                   and row["os_pid"] == pids[-1] and row["device_id"] == device
                   and row["counter_frequency_hz"] == hz and row["placement_uncertainty_ns"] == width,
                   "Inconsistent device invocation")
            _check(0 <= start < end and row["device_wall_ns"] > 0
                   and abs((end - start) * 1e9 / hz - row["device_wall_ns"]) <= math.ceil(1e9 / hz),
                   "Inconsistent device duration")
            gap = row["previous_device_gap_ns"]
            if last is None:
                _check(gap is None, "Unexpected gap before the first invocation")
            else:
                _check(start >= last and _number(gap) and abs(gap - (start - last) * 1e9 / hz) < 1e-5,
                       "Inconsistent same-device gap")
            last = end
    _check(len(set(pids)) == RANKS and sorted(pids) == sorted(meta["chip_processes"]),
           "Expected one chip process per rank")
    return runs, [chips[d] for d in devices], uncertainty / 1000


def _index(trace, runs):
    """Keep a group submission's multiple outgoing edges and verify both rendered endpoints."""
    flows = trace["metadata"]["host_flows"]
    _check(not flows["omitted_edges"], "Incomplete HostTrace flows")
    links = {}
    ends = {}
    for edge in flows["edges"]:
        relation = edge["relation"]
        if relation not in ("submit to dispatch", "launch to chip"):
            continue
        key = (relation, edge["target"])
        _check(key not in links and (edge["id"], "s") not in ends, "Ambiguous HostTrace flow")
        links[key] = edge["source"]
        ends[edge["id"], "s"] = (relation, edge["source"])
        ends[edge["id"], "f"] = (relation, edge["target"])
    by_run = {run: defaultdict(list) for run in runs}
    for event in trace["traceEvents"]:
        if event["ph"] in ("s", "f") and event["name"] in ("submit to dispatch", "launch to chip"):
            observed = (event["name"], event["bind_id"])
            _check(ends.pop((event["id"], event["ph"])) == observed, "Invalid rendered flow")
        if event["ph"] != "X":
            continue
        args = event["args"]
        name = args["source_event_name"]
        if name in ("node.submit", "node.dispatch", "node.complete", PREPARE, WALL, "chip.run.prepare_execution"):
            _check(event["pid"] == args["os_pid"] and event["id"] == args["host_block_id"]
                   and _number(event["ts"]) and _number(event["dur"]) and event["dur"] > 0,
                   "Invalid HostTrace span")
            by_run[args["run_id"]][name].append(event)
    _check(not ends and len(links) == len(runs) * RANKS * 2, "Missing HostTrace handoff")
    return by_run, links


def _step(events, chips, index, links, origin):
    """Join parent tasks by worker rank and native events by the recorded PID and invocation."""
    submits = _unique(events["node.submit"], "id")
    dispatch, complete = (
        _unique(events[name], "worker_id", attr=True) for name in ("node.dispatch", "node.complete")
    )
    by_pid = [_unique(events[name], "os_pid", attr=True)
              for name in (PREPARE, WALL, "chip.run.prepare_execution")]
    _check(len(submits) in (1, RANKS) and len(dispatch) == len(complete) == RANKS
           and all(len(group) == RANKS for group in by_pid), "Incomplete HostTrace round")
    step = {"submit": [], "dispatch": [], "prepare": [],
            "device": [], "complete": []}
    for rank, chip in enumerate(chips):
        row = chip["instances"][index]
        prepare, device, launch = (group[row["os_pid"]] for group in by_pid)
        sent, done = dispatch[rank]["args"], complete[rank]["args"]
        submit = submits[links["submit to dispatch", dispatch[rank]["id"]]]
        submitted = submit["args"]
        _check(submitted["os_pid"] == sent["os_pid"] and submitted["task_slot"] == sent["task_slot"]
               and submitted["group_size"] * len(submits) == RANKS
               and (len(submits) == 1 or submitted["worker_id"] == rank)
               and all(sent[k] == done[k] for k in ("os_pid", "task_slot", "group_index", "dispatch_id"))
               and done["outcome"] == 0, "Incorrect submission or completion")
        _check(all(sent[k] == row[k] for k in ("dispatch_id", "slot_id", "generation"))
               and all(e["args"][k] == row[k] for k in NATIVE for e in (prepare, device, launch))
               and links["launch to chip", device["id"]] == launch["id"], "Invalid native invocation identity")
        elapsed = (row["start_cycle"] - chip["instances"][0]["start_cycle"]) * 1e9 / chip["counter_frequency_hz"]
        expected = (chip["host_anchor_min_ns"] - origin + elapsed) / 1000
        _check(all(device["args"][key] == value for key, value in row.items())
               and abs(device["ts"] - expected) < 1e-5 and device["dur"] == row["device_wall_ns"] / 1000,
               "Device event differs from its clock bounds")
        _check(submit["ts"] <= dispatch[rank]["ts"] <= prepare["ts"] <= device["ts"]
               and device["ts"] + device["dur"] <= complete[rank]["ts"] + 0.001,
               "Impossible HostTrace event order")
        # Preserve the recorded submit-to-rank edges. The producer may
        # submit in a different order than the physical device list.
        if len(submits) == RANKS or rank == 0:
            step["submit"].append(_span(submit))
        step["dispatch"].append(_span(dispatch[rank]))
        step["prepare"].append(_span(prepare))
        step["device"].append(_span(device))
        step["complete"].append(_span(complete[rank]))
    return step


def _span(event):
    return [event["ts"], event["ts"] + event["dur"]]


def extract(trace: dict, devices: list[int], cases: list[tuple[str, int, list[list[float]]]]) -> dict[str, dict]:
    """Return the measured intervals of each case, aligned to the case's first measured submit.

    Clock placement affects only the drawing. Compute the gap from each chip's own
    counter deltas, drop the first gap per case and aggregate the slowest of eight
    ranks per transition. All intervals are microseconds except gap_ms.
    """
    try:
        _check(len(devices) == RANKS and all(type(d) is int and d >= 0 for d in devices), "Expected EP8 or TP8")
        _check(cases and len({name for name, _, _ in cases}) == len(cases)
               and all(type(n) is int and n >= 0 and len(samples) >= 2 for _, n, samples in cases),
               "Invalid cases or too few measured rounds")
        meta = trace["metadata"]
        count = sum(n + len(samples) for _, n, samples in cases)
        runs, chips, uncertainty = _timelines(meta, devices, count)
        by_run, links = _index(trace, runs)
        steps = [_step(by_run[run], chips, i, links, meta["timeline_origin_ns"]) for i, run in enumerate(runs)]
        result = {}
        offset = 0
        for name, warmup, samples in cases:
            first = offset + warmup
            offset = first + len(samples)
            selected = steps[first:offset]
            base = min(s for s, _ in selected[0]["submit"])
            for i, walls in enumerate(samples, first):
                _check(len(walls) == RANKS and all(
                    _number(wall) and wall == chip["instances"][i]["device_wall_ns"] / 1000
                    for wall, chip in zip(walls, chips, strict=True)), "Device wall differs from the report")
                for spans in steps[i].values():
                    for span in spans:
                        span[:] = [round(t - base, 6) for t in span]
            gaps = [[chip["instances"][i]["previous_device_gap_ns"] / 1000 for chip in chips]
                    for i in range(first + 1, offset)]
            result[name] = dict(steps=selected, gap_ms=median(map(max, gaps)) / 1000,
                                uncertainty_us=uncertainty, gaps_us=gaps)
        return result
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("Incomplete or malformed Simpler host trace") from exc
