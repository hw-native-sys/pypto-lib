# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise saved lowlat records without importing the A5 runtime."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.v41_dataset import dataset
from scripts.v41_lowlat_eval.report import write_report


def _record(tp=8, *, mode="real", stage="perf"):
    return {
        "format": "v41_lowlat_v1", "mode": mode, "stage": stage, "tp": tp,
        "devices": list(reversed(range(tp))), "prompt_tokens": 16384, "anchor": 16385, "final_anchor": 16396,
        "warmup": 1, "rounds": 2, "accepted_counts": [6, 1, 4],
        "seed": 2026, "temperature": 0.0, "top_p": 1.0, "model_revision": "abc", "build_id": "build",
        "snapshot_id": "snapshot" if mode == "real" else None,
        "rank": 5 if mode == "real" else None, "request": 1 if mode == "real" else None,
        "samples": {
            "aicore_wall_us": [[1000, 4000] * (tp // 2), [2000, 1500] * (tp // 2)],
            "device_wall_us": [[1500, 6000] * (tp // 2), [4000, 2000] * (tp // 2)],
        },
        "accuracy": None, "trace": "trace,1.log",
    }


def new_result():
    from scripts.v41_lowlat_eval.scenario import RESULT, scenario_fields

    capture = dataset.snapshot_records()["16384"]
    inputs = {key: capture[key] for key in ("dataset_id", "prompt_sha256", "snapshot_id", "checkpoint_identity",
                                              "capture_pins", "serving_build", "model_source_identity")}
    return dict(_record(), **scenario_fields(), **inputs, format=RESULT, accepted_counts=[1, 5, 5],
                request=0, engram_storage="device")


class ReportTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "reports"
        self.csv = self.root / "report.csv"
        self.md = self.root / "report.md"

    def test_replay_in_both_languages(self):
        records = [_record(), _record(2, mode="smoke", stage="run")]
        records[0]["summary"] = {"accepted_tokens": 800}
        write_report(self.root, records, archive=True)
        self.assertIn("合成冒烟", self.md.read_text(encoding="utf-8"))
        original = self.csv.read_bytes()
        write_report(self.root, records, "en", archive=True)
        self.assertEqual(self.csv.read_bytes(), original)
        text = self.md.read_text(encoding="utf-8")
        self.assertIn("Synthetic smoke", text)
        self.assertIn("[16391, 16396)", text)
        self.assertEqual(text.count("Not checked"), 2)
        with self.csv.open(encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["metric"] for r in rows[:2]], ["AICore wall", "Device wall"])
        self.assertEqual(rows[0]["accepted_tokens"], "5")
        self.assertEqual(rows[0]["trace"], "trace,1.log")
        self.assertEqual(rows[0]["accuracy_passed"], "")
        self.assertEqual(rows[0]["p50_ms"], "3.0")
        self.assertEqual(rows[1]["tpot_ms"], "2.0")
        self.assertEqual(rows[1]["tokens_per_second"], "500.0")
        self.assertEqual(json.loads(rows[2]["devices"]), [1, 0])
        self.assertEqual(json.loads(rows[2]["per_rank_median_ms"]), [1.5, 2.75])

    def test_report_preserves_component_selection(self):
        record = dict(_record(), version_mode="latest", pins={"pypto": "b" * 40}, simpler_commit="c" * 40)
        write_report(self.root, [record], "en", archive=True)
        self.assertIn("PyPTO `" + "b" * 40 + "`", self.md.read_text())
        self.assertIn("Simpler `" + "c" * 40 + "`", self.md.read_text())
        with self.csv.open(encoding="utf-8") as source:
            self.assertTrue(all(row["version_mode"] == "latest" for row in csv.DictReader(source)))

    def test_real_tp8_performance_contract(self):
        fixed = new_result()
        write_report(self.root, [fixed], "en")
        self.assertIn("fixed 5", self.md.read_text())
        write_report(self.root, [dict(fixed, routed_layout="nz")], "en")
        self.assertIn("NZ", self.md.read_text())
        with self.assertRaisesRegex(ValueError, "layout"):
            write_report(self.root, [dict(fixed, routed_layout="other")], "en")
        with self.csv.open(encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(rows[0]["accepted_tokens"], "10")
        self.assertEqual(rows[0]["verify_width"], "8")
        self.assertEqual(rows[0]["routed_layout"], "nz")
        self.assertEqual(rows[0]["fixed_accept"], "5")
        self.assertEqual(rows[1]["tpot_ms"], "1.0")
        for field, value in (("batch", 2), ("tp", 4), ("draft_tokens", 5), ("fixed_accept", 4),
                             ("fixed_accept", 7), ("verify_width", 6), ("mode", "smoke"), ("prompt_tokens", 8192),
                             ("accepted_counts", [1, 4, 6]), ("accepted_counts", [1, 6, 6]),
                             ("stage", "accuracy"), ("accuracy", {})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                write_report(self.root, [{**fixed, field: value}])
        six = dict(fixed, fixed_accept=6, accepted_counts=[1, 6, 6], final_anchor=16398, routed_layout="nz")
        write_report(self.root, [six], "en")
        self.assertIn("fixed 6", self.md.read_text())
        with self.csv.open(encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(rows[0]["accepted_tokens"], "12")
        self.assertEqual(rows[0]["fixed_accept"], "6")
        archived_256k = {k: v for k, v in six.items()
                         if k not in ("dataset_id", "prompt_sha256", "capture_pins", "serving_build")}
        archived_256k.update(prompt_tokens=262144, anchor=262144, final_anchor=262157)
        write_report(self.root, [archived_256k], "en", archive=True)
        self.assertIn("| 262144 |", self.md.read_text())
        with self.assertRaises(ValueError):
            write_report(self.root, [dict(six, accepted_counts=[1, 5, 5], final_anchor=16396)])
        with self.assertRaises(ValueError):
            write_report(self.root, [fixed, _record()])

    def test_custom_256k_performance_report(self):
        result = new_result()
        result.update(prompt_tokens=262144, anchor=262145, final_anchor=262156,
                      snapshot_validation="custom_256k_performance")
        write_report(self.root, [result], "en")
        self.assertIn("262144", self.md.read_text())

    def test_locked_capture_and_archived_report_are_separate(self):
        current = new_result()
        archived = {k: v for k, v in current.items()
                    if k not in ("dataset_id", "prompt_sha256", "capture_pins", "serving_build")}
        archived["snapshot_id"] = "old"
        with self.assertRaisesRegex(ValueError, "archive"):
            write_report(self.root, [archived], "en")
        write_report(self.root, [archived], "en", archive=True)
        self.assertIn("Archived inputs", self.md.read_text())
        for archive in (True, False):
            with self.subTest(archive=archive), self.assertRaises(ValueError):
                write_report(self.root, [archived, current], "en", archive=archive)
        write_report(self.root, [current], "en")
        self.assertIn(current["dataset_id"], self.md.read_text())
        with self.csv.open() as stream:
            for row in csv.DictReader(stream):
                self.assertEqual(row["prompt_sha256"], current["prompt_sha256"])
        for field, value in (("dataset_id", "other"), ("prompt_sha256", "other"), ("snapshot_id", "old"),
                             ("capture_pins", {}), ("serving_build", "old"), ("model_source_identity", "old"),
                             ("request", 1), ("checkpoint_identity", "other")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                write_report(self.root, [dict(current, **{field: value})])

    def test_failed_reference_comparison(self):
        record = _record(stage="accuracy")
        record["accuracy"] = {"passed": False, "matched": 2, "required": 4, "first_mismatch": 2}
        write_report(self.root, [record], "en", archive=True)
        self.assertIn("Fail 2/4, first mismatch 2", self.md.read_text(encoding="utf-8"))
        record["accuracy"].update(passed=True, matched=4, first_mismatch=None)
        write_report(self.root, [record], "en", archive=True)
        self.assertIn("Pass 4/4", self.md.read_text(encoding="utf-8"))

    def test_reject_unsupported_accuracy_claims(self):
        result = {"passed": True, "matched": 4, "required": 4, "first_mismatch": None}
        for record in (_record(), _record(4, mode="smoke", stage="run")):
            with self.assertRaises(ValueError):
                write_report(self.root, [dict(record, accuracy=result)])
        for invalid in (None, dict(result, matched=2), dict(result, first_mismatch=1)):
            with self.assertRaises(ValueError):
                write_report(self.root, [dict(_record(stage="accuracy"), accuracy=invalid)])

    def test_reject_unverified_real_run(self):
        with self.assertRaisesRegex(ValueError, "Missing reference"):
            write_report(self.root, [_record(stage="run")])

    def test_invalid_records_fail_before_writing(self):
        for field, value in (
            ("format", "v41_dspark_snapshot_v1"), ("tp", 4), ("devices", [1] * 8), ("rank", 8),
            ("snapshot_id", None), ("accepted_counts", [0, 1, 4]), ("accepted_counts", [1, 4]),
            ("final_anchor", 16390), ("warmup", -1), ("rounds", 3),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                write_report(self.root, [_record(), {**_record(), field: value}])
        for invalid in ([[1000] * 8], [[1000] * 2] * 2, [[float("nan")] * 8] * 2):
            record = _record()
            record["samples"]["device_wall_us"] = invalid
            with self.assertRaises(ValueError):
                write_report(self.root, [record])
        self.assertFalse(self.csv.exists())
        self.assertFalse(self.md.exists())


if __name__ == "__main__":
    unittest.main()
