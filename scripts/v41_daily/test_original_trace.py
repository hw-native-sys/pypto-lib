# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Synthetic eight-rank coverage of full and measured public HostTrace exports."""

from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from host_report import add_swimlanes
from original_trace import original_accuracy, originals
from test_trace_data import DEVICES, capture
from trace_data import extract


def _capture():
    trace, cases = capture(True)
    labels = {"node.submit": "Submit", "node.dispatch": "Dispatch", "chip.run.bind": "Native Prepare",
              "chip.run.prepare_execution": "Prepare Execution", "chip.run.runner_run.device_wall": "Chip Execution",
              "node.complete": "node.complete"}
    trace["displayTimeUnit"] = "ns"
    blocks = {}
    for event in trace["traceEvents"]:
        if event["ph"] != "X":
            continue
        source = event["args"]["source_event_name"]
        kind = "host_device_execution" if labels[source] == "Chip Execution" else "host_operation"
        event.update(name=labels[source], cat=kind, cname="good", tid=event["pid"])
        blocks[event["id"]] = event
    for event in trace["traceEvents"]:
        if event["ph"] in ("s", "f"):
            block = blocks[event["bind_id"]]
            event.update(cat="host_flow", args={"evidence": "private"}, ts=block["ts"],
                         pid=block["pid"], tid=block["tid"])
    trace["traceEvents"].append(dict(ph="M", name="process_name", pid=100,
                                     args={"name": "L2 Chip Worker / private"}))
    return trace, [(key, n, walls) for key, (_, n, walls) in zip(("16K", "128K"), cases, strict=True)]


class OriginalTraceTests(unittest.TestCase):
    def test_accuracy_keeps_spans_flows_and_logical_threads(self):
        trace, _ = _capture()
        text = original_accuracy(trace, DEVICES)
        self.assertNotIn("private", text)
        self.assertNotIn("os_pid", text)
        self.assertNotIn("start_cycle", text)
        events = json.loads(text)["traceEvents"]
        self.assertEqual(len(events), len(trace["traceEvents"]))
        self.assertEqual(events[-1]["args"]["name"], "L2 Chip Worker / Rank 0")
        self.assertEqual({e["pid"] for e in events}, set(range(1, 10)))
        for old, new in zip(trace["traceEvents"], events, strict=True):
            for name in ("name", "ph", "ts", "dur", "id", "bind_id"):
                self.assertEqual(old.get(name), new.get(name))

    def test_keep_spmd_and_calendar_layout_spans_without_native_attributes(self):
        trace, _ = _capture()
        labels = ("chip.spmd_read", "chip.run.bind.calendar.layout")
        for index, label in enumerate(labels):
            trace["traceEvents"].append(dict(
                ph="X", name=label, pid=100, tid=102, ts=41, dur=0.75, id=f"host_block_{9000 + index}",
                cat="host_operation", cname="cq_build_running",
                args=dict(source_event_name=label, attrs="private", run_id=3),
            ))
        events = json.loads(original_accuracy(trace, DEVICES))["traceEvents"]
        for event, label in zip(events[-2:], labels, strict=True):
            self.assertEqual(event["name"], label)
            self.assertEqual(event["args"], dict(source_event_name=label, run_id=3, rank=0))

    def test_reject_unknown_or_incomplete_events(self):
        for invalid in (dict(name="private"), dict(dur=float("nan")), dict(id="private")):
            trace, _ = _capture()
            trace["traceEvents"][0].update(invalid)
            with self.assertRaises(ValueError):
                original_accuracy(trace, DEVICES)
        trace, _ = _capture()
        trace["traceEvents"].remove(next(e for e in trace["traceEvents"] if e["ph"] == "s"))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            original_accuracy(trace, DEVICES)

    def test_throughput_requires_all_batches_and_their_rank_samples(self):
        trace, _ = _capture()
        batches = (8, 16, 32, 64, 128, 256)
        wall = [float(rank + 1) for rank in range(8)]
        raw = {"performance": {"primary": [
            dict(per_rank_batch=batch, rounds=7, warmup=1, devices=DEVICES) for batch in batches
        ]}}
        rows = [f"{batch},{step},{rank},{us}" for batch in batches for step in range(1, 8)
                for rank, us in enumerate(wall)]
        files = {"report.md": "# EP64\n", "report.csv": "per_rank_batch\n" + "".join(f"{b}\n" for b in batches),
                 "samples.csv": "per_card,step,rank,device_wall_us\n" + "\n".join(rows)}
        with TemporaryDirectory() as root:
            directory = Path(root)
            (directory / "host-traces").mkdir()
            projections = {}
            for batch in batches:
                key = f"B{batch}"
                (directory / f"host-traces/HostTrace-{key}.json").write_text(json.dumps(trace))
                projections.update(extract(trace, DEVICES, [(key, 1, [wall] * 7)]))
            add_swimlanes(files, "throughput", raw, projections)
            files["raw.json"] = json.dumps(raw)
            exports = originals("throughput", directory, files)
            self.assertEqual(len(exports), 12)
            for b in batches:
                self.assertIn(f"HostTrace-B{b}-measured.json", exports)
                self.assertEqual(exports[f"HostTrace-B{b}.json"], original_accuracy(trace, DEVICES))
            raw["performance"]["primary"].pop()
            with self.assertRaisesRegex(ValueError, "trace cases"):
                originals("throughput", directory, {**files, "raw.json": json.dumps(raw)})

    def test_measured_cases_validate_both_projections_and_exclude_warmups(self):
        trace, cases = _capture()
        raw = [dict(devices=DEVICES, prompt_tokens=n, warmup=warmup, samples={"device_wall_us": samples})
               for n, (_, warmup, samples) in zip((16384, 131072), cases, strict=True)]
        files = {"report.md": "# TP8\n", "report.csv": "prompt_tokens\n16384\n131072\n"}
        add_swimlanes(files, "lowlat", raw, extract(trace, DEVICES, cases))
        files["raw.json"] = json.dumps(raw)
        with TemporaryDirectory() as root:
            directory = Path(root)
            (directory / "host-traces").mkdir()
            (directory / "host-traces/HostTrace-TP8.json").write_text(json.dumps(trace))
            exports = originals("lowlat", directory, files)
            self.assertEqual(exports["HostTrace-TP8.json"], original_accuracy(trace, DEVICES))
            for case, runs in (("16K", {3, 4, 5}), ("128K", {7, 8, 9})):
                events = json.loads(exports[f"HostTrace-{case}-measured.json"])["traceEvents"]
                blocks = {e["id"]: e for e in events if e["ph"] == "X"}
                self.assertEqual({e["args"]["run_id"] for e in blocks.values()}, runs)
                self.assertEqual(sum(e["cat"] == "host_device_execution" for e in blocks.values()), 24)
                flows = [e for e in events if e["ph"] in ("s", "f")]
                self.assertTrue(all(e["bind_id"] in blocks for e in flows))
                self.assertEqual(set(Counter(e["id"] for e in flows).values()), {2})
            for field in ("host-16k.json", "host-128k.svg"):
                with self.assertRaisesRegex(ValueError, "swimlane differ"):
                    originals("lowlat", directory, {**files, field: "stale"})
            raw[1]["samples"]["device_wall_us"][0][0] += 1
            with self.assertRaisesRegex(ValueError, "Device wall"):
                originals("lowlat", directory, {**files, "raw.json": json.dumps(raw)})


if __name__ == "__main__":
    unittest.main()
