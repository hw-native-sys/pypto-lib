# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise native token checks and separate Host and Device publication contracts."""

from datetime import datetime, timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import daily
import deepinfer
import publish
import reports
import throughput


class ThreeGroupTest(unittest.TestCase):
    def test_no_merging_separate_sweeps_across_dates(self):
        start = datetime(2026, 12, 24, 20, tzinfo=reports.BEIJING)
        end = start + timedelta(hours=5)
        self.assertEqual(publish.measurement_window([end, start], 2, True), (start, end))
        for dates, grouped in (([start], True), ([start, end], False),
                               ([start, start + timedelta(days=1)], True)):
            with self.assertRaises(ValueError):
                publish.measurement_window(dates, 2, grouped)

    def test_replay_summary_matches_raw_result(self):
        throughput._check_replay_summary({}, {})
        data = dict(replay_mode="ordered_two_inflight", host_buffer_slots=2, post_state_source="step_feedback",
                    host_interval_median_ms=11.5)
        throughput._check_replay_summary(data, dict(data))
        for key in data:
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "replay summary"):
                throughput._check_replay_summary(data, {**data, key: None})

    def test_accuracy_timing_counts_observed_transitions(self):
        steps = [dict(submit=[[x, x + 1]], complete=[[x + 9, x + 10]]) for x in (0, 11, 19, 32)]
        meta = dict(steps=steps, gap_ms=0.08, gaps_us=[[1500], [50], [80]])
        result = dict(host_buffer_slots=2, post_state_checked=True, post_state_source="step_feedback",
                      steps=[dict(host_result_interval_ms=v) for v in (50, 13, 11, 12)],
                      verified_steps=4, host_interval_median_ms=12)
        text = throughput._accuracy_timing(meta, result)
        self.assertIn("1/2 | 0.0800 / 1.5000", text)
        for change in (dict(post_state_checked=False), dict(host_buffer_slots=1),
                       dict(host_interval_median_ms=0)):
            with self.assertRaises(ValueError):
                throughput._accuracy_timing(meta, dict(result, **change))

    def test_assignment(self):
        source = Path("run/throughput")
        plan = list(daily.stages(Path("site"), "throughput", source, "latest"))
        self.assertEqual(len(plan), 7)
        self.assertEqual(plan[0][1][2:], ["accuracy", source / "accuracy"])
        for index, case in enumerate(("8,16", "32,64", "128,256")):
            for offset, group in ((1, "host"), (4, "device")):
                self.assertEqual(plan[index + offset][1][2:], [group, source / group, case])
        self.assertEqual(len(list(daily.stages(Path("site"), "lowlat", Path("tp8"), "latest"))), 1)

    def test_cold_after_opening_accuracy_log(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            folder = work / "throughput" / "accuracy"
            folder.mkdir(parents=True)
            (folder / "display-accuracy.log").write_text("gate failed")
            daily.retire_cold_attempt(work, ["bash", "board.sh", "accuracy", folder])
            self.assertFalse(folder.exists())
            log, = work.glob("cold-ep8-*/accuracy/display-accuracy.log")
            self.assertEqual(log.read_text(), "gate failed")

    def test_cold_between_workers_discards_only_the_interrupted_pair(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)
            folder = work / "throughput" / "host"
            (folder / "ep64").mkdir(parents=True)
            target = folder / "tasks" / "traces-case"
            target.mkdir(parents=True)
            (target / "b128.strace.log").write_text("first worker")
            earlier = folder / "ep64" / "gb512.json"
            earlier.write_text("complete")
            (folder / "ep64" / "gb1024.json").write_text("incomplete pair")
            (folder / "display-128_256.log").write_text("interrupted")
            daily.retire_cold_attempt(work, ["bash", "board.sh", "host", folder, "128,256"])
            self.assertEqual(list((folder / "ep64").iterdir()), [earlier])
            self.assertFalse(target.exists())
            self.assertFalse((folder / "display-128_256.log").exists())
            archive, = work.glob("cold-host-*")
            self.assertEqual((archive / "gb1024.json").read_text(), "incomplete pair")

    def test_host_takes_the_full_interval_and_validates_median(self):
        times = [1_000_000 * k for k in (*range(12), 32)]
        row = dict(host_result_monotonic_ns=times, host_timing="result_interval", host_buffer_slots=2,
                   enable_chip_swimlane=0)
        self.assertEqual(reports.host_interval(row, row, 1., 8), 3.)
        for changed in (dict(enable_chip_swimlane=1), dict(host_buffer_slots=1),
                        dict(host_result_monotonic_ns=times[:12]), dict(host_step_mean_ms=1)):
            with self.assertRaises(ValueError):
                reports.host_interval(dict(row, **changed), row, 1., 8)
        with self.assertRaises(ValueError):
            reports.host_interval(row, row, 3., 8)

    def test_six_independent_comparisons_with_pinned_links(self):
        info = dict(**reports.input_versions("throughput"), cann="9.3", ptoas="0.85", version_mode="latest",
                    **dict.fromkeys(("driver", "pypto", "pypto_lib", "simpler", "pto_isa"), "a" * 40))
        baseline = deepinfer.load(info)
        data = dict(accuracy=dict(passed_requests=8, total_requests=8, matched_tokens=16, required_tokens=16,
                                  answers=reports.dataset.question_answers()))
        files = {"report.md": "# Test", "accuracy-HostTrace-EP8.json": "{}", "accuracy.svg": "<svg/>"}
        for stage in ("accuracy", "host", "device"):
            files[stage + "-report.md"] = "# Measurement"
            files[stage + "-display.log"] = "Passed"
        for stage in ("host", "device"):
            data[stage] = []
            for b in reports.BATCHES:
                ref = baseline[b][stage + "_ms"]
                data[stage].append(dict(batch=b, pypto_ms=ref * .75, deepinfer_ms=ref, gap_ms=1, max_gap_ms=2))
                files[f"{stage}-HostTrace-B{b}.json"] = "{}"
                files[f"{stage}-host-b{b}.svg"] = "<svg/>"
        base = f"https://github.com/{publish.FORK}/blob/PREVIEW/throughput"
        text = throughput.comment(data, info, base, 1_800_000_000)
        self.assertEqual(text.count("-25.00%"), 12)
        self.assertEqual(text.count("[打屏]"), 3)
        self.assertEqual(text.count("[Perfetto]"), 13)
        self.assertIn(f"{baseline[256]['device_ms']:.4f}", text)
        self.assertIn(f"{baseline[256]['host_ms']:.4f}", text)
        self.assertNotIn(info["dataset_id"][:12], text)
        publish.check_links(text, files, "throughput")
        del files["host-HostTrace-B256.json"]
        with self.assertRaisesRegex(ValueError, "Missing comment artifact"):
            publish.check_links(text, files, "throughput")

    def test_device_report_charges_wait_separately(self):
        rows = [dict(batch=8, pypto_ms=8, host_ms=10, deepinfer_ms=12, gap_ms=2, max_gap_ms=8)]
        text = throughput._timing_report("device", rows, "Measured")
        self.assertIn("| 8 | 64 | 8.0000 | 12.0000 | -33.33%", text)
        self.assertIn("| 8 | 8.0000 | 10.0000 | 2,800 |", text)
        self.assertIn("device-HostTrace-B8.json", text)
        self.assertIn("2.0000 / 8.0000", text)
        self.assertIn("2.0000 / 8.0000", throughput._console("device", rows))

    def test_report_links_are_scoped_to_one_stage(self):
        raw = {"report.md": "![plot](host-b8.svg)", "host-b8.svg": "image"}
        result = throughput._stage_files("device", raw)
        self.assertIn("(device-host-b8.svg)", result["device-report.md"])
        self.assertEqual(result["device-host-b8.svg"], "image")
