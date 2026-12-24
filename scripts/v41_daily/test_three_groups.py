# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise native token checks and separate Host and Device publication contracts."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import daily
import deepinfer
import publish
import reports
import throughput


class ThreeGroupTest(unittest.TestCase):
    def test_assignment(self):
        source = Path("run/throughput")
        plan = list(daily.stages(Path("site"), "throughput", source, "latest"))
        self.assertEqual(len(plan), 7)
        self.assertEqual(plan[0][1][2:], ["accuracy", source / "accuracy"])
        for index, case in enumerate(("8,16", "32,64", "128,256")):
            for offset, group in ((1, "host"), (4, "device")):
                self.assertEqual(plan[index + offset][1][2:], [group, source / group, case])
        self.assertEqual(len(list(daily.stages(Path("site"), "lowlat", Path("tp8"), "latest"))), 1)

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
        data = dict(accuracy=dict(passed_requests=8, total_requests=8, matched_tokens=512, required_tokens=512))
        files = {"report.md": "# Test", "accuracy-HostTrace-EP8.json": "{}", "accuracy.svg": "<svg/>"}
        for stage in ("accuracy", "host", "device"):
            files[stage + "-report.md"] = "# Measurement"
            files[stage + "-display.log"] = "Passed"
        for stage in ("host", "device"):
            data[stage] = []
            for b in reports.BATCHES:
                ref = baseline[b][stage + "_ms"]
                data[stage].append(dict(batch=b, pypto_ms=ref * .75, deepinfer_ms=ref, gap_ms=1))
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

    def test_report_links_are_scoped_to_one_stage(self):
        raw = {"report.md": "![plot](host-b8.svg)", "host-b8.svg": "image"}
        result = throughput._stage_files("device", raw)
        self.assertIn("(device-host-b8.svg)", result["device-report.md"])
        self.assertEqual(result["device-host-b8.svg"], "image")
