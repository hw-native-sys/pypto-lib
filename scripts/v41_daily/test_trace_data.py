# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU-only HostTrace tests for group submission and independent TP8 requests."""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from host_report import add_swimlanes
from trace_data import extract


DEVICES = [21, 20, 7, 6, 3, 2, 1, 0]


def capture(group, *, overlap=False):
    """Use shuffled physical device IDs, unrelated counter epochs and two clock rates."""
    events, edges, chips = [], [], []
    pids = list(range(100, 108))
    meta = dict(
        timeline_origin_ns=9000,
        chip_processes=pids,
        chip_execution={"devices": chips},
        host_flows={"edges": edges, "omitted_edges": []},
    )

    def span(kind, pid, ts, dur=0.1, **attrs):
        key = f"host_block_{len(events)}"
        args = dict(host_block_id=key, os_pid=pid, source_event_name=kind, attrs="private", **attrs)
        events.append(dict(id=key, ph="X", pid=pid, ts=ts, dur=dur, args=args))
        return key

    def flow(relation, src, dst):
        idx = len(edges)
        edges.append(dict(id=idx, relation=relation, source=src, target=dst))
        for phase, block in (("s", src), ("f", dst)):
            events.append(dict(id=idx, ph=phase, name=relation, bind_id=block))

    for r, device in enumerate(DEVICES):
        width = (1 + r) * 100
        chips.append(dict(
            device_id=device, instances=[], counter_frequency_hz=(1 + r % 2) * 100_000_000,
            host_anchor_min_ns=19_000, host_anchor_max_ns=19_000 + width, placement_uncertainty_ns=width,
        ))
    walls = []
    starts = [0, 200, 230, 270, 1000, 2000, 2100, 2300]
    if overlap:
        starts[2:4] = [211, 222]
    for index, start in enumerate(starts):
        run = index + 2
        if group:
            submit = span("node.submit", 17, start, task_slot=0, group_size=8, run_id=run)
        values = []
        for rank, chip in enumerate(chips):
            pid = pids[rank]
            wall = rank + 1
            values.append(float(wall))
            shared = dict(run_id=run, worker_id=rank, task_slot=0 if group else rank)
            if not group:
                submit = span("node.submit", 17, start + rank * 0.2, group_size=1, **shared)
            native = dict(dispatch_id=index + 1, generation=run, slot_id=index % 2)
            task = dict(**shared, group_index=rank if group else 0)
            sent = span("node.dispatch", 17, start + 3, **task, **native)
            flow("submit to dispatch", submit, sent)
            identity = dict(**native, run_id=run, host_invocation=index + 1)
            span("chip.run.bind", pid, start + 5, **identity)
            launch = span("chip.run.prepare_execution", pid, start + 6, **identity)
            hz = chip["counter_frequency_hz"]
            cycle = 10**16 + rank * 10**14 + start * (hz // 10**6)
            row = dict(**identity, device_id=chip["device_id"], counter_frequency_hz=hz,
                       start_cycle=cycle, end_cycle=cycle + wall * (hz // 10**6), device_wall_ns=wall * 1000,
                       previous_device_gap_ns=(start - starts[index-1] - wall)*1000 if index else None,
                       placement_uncertainty_ns=chip["placement_uncertainty_ns"])
            chip["instances"].append(dict(os_pid=pid, **row))
            device = span("chip.run.runner_run.device_wall", pid, start + 10, wall, **row)
            flow("launch to chip", launch, device)
            span("node.complete", 17, start + 20, outcome=0, dispatch_id=index + 1, **task)
        walls.append(values)
    chips.reverse()
    return dict(metadata=meta, traceEvents=events), [("A", 1, walls[1:4]), ("B", 1, walls[5:8])]


class TraceDataTests(unittest.TestCase):
    def test_overlapping_groups_reuse_slots_and_keep_same_card_gaps(self):
        trace, cases = capture(True, overlap=True)
        trace["traceEvents"].reverse()
        data = extract(trace, DEVICES, cases)
        steps = data["A"]["steps"]
        self.assertLess(steps[1]["prepare"][7][1], steps[0]["device"][7][1])
        self.assertEqual(data["A"]["gaps_us"], [list(range(10, 2, -1))] * 2)
        files = {"report.csv": "prompt_tokens\n16384\n131072\n", "report.md": "# TP8\n"}
        metrics = add_swimlanes(files, "lowlat", [{}, {}], {"16K": data["A"], "128K": data["B"]})
        self.assertEqual(metrics, [(0.010, 2, 2), (0.149, 0, 2)])
        prepare = next(e["args"] for e in trace["traceEvents"]
                       if e.get("args", {}).get("source_event_name") == "chip.run.bind")
        prepare["slot_id"] ^= 1
        with self.assertRaisesRegex(ValueError, "Invalid native invocation identity"):
            extract(trace, DEVICES, cases)

    def test_warmups_and_gaps_between_cases_are_excluded(self):
        for grouped in (True, False):
            trace, cases = capture(grouped)
            data = extract(trace, DEVICES, cases)
            self.assertEqual(data["A"]["gaps_us"], [[float(v - r) for r in range(8)] for v in (29, 39)])
            self.assertEqual(data["A"]["gap_ms"], 0.034)
            self.assertEqual(data["B"]["gap_ms"], 0.149)
            self.assertNotIn("private", json.dumps(data))
            for result in data.values():
                self.assertEqual(result["uncertainty_us"], 0.8)
                self.assertEqual(len(result["steps"]), 3)
                first = result["steps"][0]
                self.assertEqual(first["submit"][0], [0, 0.1])
                self.assertEqual(len(first["submit"]), 1 if grouped else 8)
                self.assertEqual(first["device"], [[10, 11 + r] for r in range(8)])

    def test_reject_incomplete_trace(self):
        for name in ("node.complete", "node.dispatch", "node.submit", "chip.run.bind",
                     "chip.run.runner_run.device_wall", "submit to dispatch", "launch to chip"):
            trace, cases = capture(False)
            events = trace["traceEvents"]
            target = next(e for e in events if e.get("name") == name
                          or e.get("args", {}).get("source_event_name") == name)
            events.remove(target)
            with self.subTest(name=name), self.assertRaises(ValueError):
                extract(trace, DEVICES, cases)

    def test_reject_wrong_cycles_or_invocation(self):
        for field, value in (("previous_device_gap_ns", 0), ("start_cycle", 0), ("device_wall_ns", 0),
                             ("run_id", 74), ("os_pid", 1123), ("counter_frequency_hz", 0)):
            trace, cases = capture(True)
            trace["metadata"]["chip_execution"]["devices"][0]["instances"][2][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                extract(trace, DEVICES, cases)

    def test_reject_rewired_submission_or_wrong_device_placement(self):
        trace, cases = capture(False)
        edges = trace["metadata"]["host_flows"]["edges"]
        submit = next(e for e in edges if e["relation"] == "submit to dispatch")
        submit["source"] = "wrong_block"
        with self.assertRaises(ValueError):
            extract(trace, DEVICES, cases)
        trace, cases = capture(False)
        device = next(e for e in trace["traceEvents"] if e.get("args", {}).get("device_id") == 7)
        device["ts"] += 5
        with self.assertRaises(ValueError):
            extract(trace, DEVICES, cases)

    def test_reject_wrong_sample_order_and_incomplete_flows(self):
        trace, cases = capture(True)
        with self.assertRaises(ValueError):
            extract(trace, DEVICES[::-1], cases)
        with self.assertRaises(ValueError):
            extract(trace, DEVICES, cases[:1])
        cases[-1][2][0][4] += 0.001
        with self.assertRaises(ValueError):
            extract(trace, DEVICES, cases)
        trace, cases = capture(True)
        trace["metadata"]["host_flows"]["omitted_edges"].append({"reason": "ambiguous"})
        with self.assertRaises(ValueError):
            extract(trace, DEVICES, cases)


if __name__ == "__main__":
    unittest.main()
