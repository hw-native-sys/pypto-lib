# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for the async Kernel daily guard."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import performance as perf


def cohort(ms):
    # One long-tail row must not change the median. Ignore the five slow initial gaps.
    return [dict(request_id=str(i), tokens=perf.EXPECTED,
                 timestamps_ns=[(min(j, 5) * 100 + max(0, j - 5) * (ms if i else 200)) * 10**6
                                for j in range(128)]) for i in range(16)]


class PerformanceTest(unittest.TestCase):
    def test_steady_intervals(self):
        self.assertEqual((len(perf.PROMPT), len(perf.EXPECTED)), (3338, 128))
        rows = cohort(32)
        self.assertEqual(perf.summarize(rows), dict(tpot_ms=32, p99_ms=32, tokens_per_second=500))
        for row in rows:
            row["timestamps_ns"][-1] += 122_000_000
        self.assertEqual(perf.summarize(rows)["tpot_ms"], 33)

    def test_bad_streams(self):
        for change in (dict(request_id="1"), dict(tokens=[0] * 128), dict(timestamps_ns=[1] * 128),
                       dict(timestamps_ns=list(range(127)))):
            rows = cohort(32)
            rows[0].update(change)
            with self.assertRaises(ValueError):
                perf.summarize(rows)
        with self.assertRaises(ValueError):
            perf.summarize(cohort(32)[:-1])
        with self.assertRaises(ValueError):
            perf.measure(lambda: [cohort(32)] * 7, None)

    def test_per_case_limits(self):
        self.assertEqual(perf.limits(""), {})
        valid = dict.fromkeys(perf.CASES, 35)
        self.assertEqual(perf.limits(json.dumps(valid)), valid)
        for invalid in ({}, {"other": 35}, {**valid, "other": 35},
                        *({**valid, "tmr-eager": x} for x in (True, 0, -1, "35", None, float("nan"), float("inf")))):
            with self.assertRaises(ValueError):
                perf.limits(json.dumps(invalid))

    def test_confirmation_only_after_breach(self):
        for limit, series, verdict in ((None, [36], "unrated"), (35, [35], "pass"),
                                       (35, [36, 34], "pass"), (35, [36, 37], "regression")):
            sample = Mock(side_effect=[[cohort(100)] + [cohort(ms)] * 7 for ms in series])
            result = perf.measure(sample, limit)
            self.assertEqual(result["status"], verdict)
            self.assertEqual([a["mean_ms"] for a in result["attempts"]], series)
            self.assertEqual(sample.call_count, len(series))

    def test_report_requires_all_cases(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            self.assertEqual(perf.publish(root), 1)
            path = root / "performance-result.json"
            result = perf.measure(lambda: [cohort(34)] * 8, None)
            report = dict.fromkeys(perf.CASES, result)
            path.write_text(json.dumps(report))
            self.assertEqual(perf.publish(root), 0)
            report.pop("hbg-capture")
            path.write_text(json.dumps(report))
            self.assertEqual(perf.publish(root), 1)

    def test_timing_must_match_audited_process(self):
        baseline = dict(runtime="tmr", mode="capture", async_scheduling=True, device_id=3,
                        input_tokens_per_request=3338, output_tokens_per_request=128,
                        engine_exit_code=0, artifact_metadata_sha256="a", packages={}, model_sources={})
        for override in ({}, {"mode": "eager"}, {"async_scheduling": False}, {"engine_exit_code": 1},
                         {"device_id": 1}, {"artifact_metadata_sha256": "b"}, {"packages": {"vllm": "other"}}):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)

                def launch(cmd, *, check):
                    self.assertTrue(check)
                    stage = cmd[-1]
                    record = baseline.copy()
                    if stage != "audit":
                        record.update(override)
                        record["request_streams"] = [cohort(32)] * 8
                    (root / f"tmr-capture-{stage}-result.json").write_text(json.dumps(record))

                with patch("performance.subprocess.run", side_effect=launch) as process:
                    if override:
                        with self.assertRaises(ValueError):
                            perf.run_case_series(root, "tmr-capture", 35)
                    else:
                        self.assertEqual(perf.run_case_series(root, "tmr-capture", 35)["status"], "pass")
                    self.assertEqual([call.args[0][-1] for call in process.call_args_list], ["audit", "timing"])


if __name__ == "__main__":
    unittest.main()
