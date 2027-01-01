# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the frozen throughput comparisons on CPU without accelerator dependencies."""

import csv
import io
import json
from pathlib import Path
import shutil
from statistics import median
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deepinfer
import reports


class DeepInferTests(unittest.TestCase):
    def setUp(self):
        self.versions = reports.input_versions("throughput")

    def test_frozen_columns(self):
        rows = deepinfer.load(dict(self.versions, driver="new", pypto="new", simpler="new"))
        self.assertEqual(list(rows), [8, 16, 32, 64, 128, 256])
        self.assertTrue(all(set(row) == {"device_ms", "host_ms"} for row in rows.values()))
        self.assertEqual(
            [row["host_ms"] for row in rows.values()],
            [12.3038393, 13.158347, 16.510165, 24.5863729, 44.2068557, 82.2428994],
        )
        self.assertEqual(
            [row["device_ms"] for row in rows.values()],
            [9.53406572341919, 10.557739734649658, 13.612208843231201,
             22.114213943481445, 39.94411659240723, 74.82080459594727],
        )

    def test_every_capture_identity_is_required(self):
        inputs = json.loads(deepinfer.files()["deepinfer.json"])["inputs"]
        self.assertTrue({"dataset_id", "snapshot_id", "checkpoint_identity", "prompt_sha256",
                         "capture_manifest_sha256", "capture_source_identity", "serving_build"} <= inputs.keys())
        for name in inputs:
            missing = self.versions.copy()
            missing.pop(name)
            for changed in (missing, dict(self.versions, **{name: "changed"})):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                    deepinfer.load(changed)

    def test_host_uses_last_warmup_and_latest_rank(self):
        # The slowest rank can change between the first and last return.
        rows = list(csv.DictReader(io.StringIO(deepinfer.files()["deepinfer-host.csv"])))
        self.assertEqual(len(rows), 6 * 3 * 13)
        means = []
        for g in ("1", "2", "3"):
            steps = [r for r in rows if r["batch"] == "128" and r["group"] == g and int(r["step"]) >= 0]
            returns = [max(int(row[f"r{i}_ns"]) for i in range(8)) for row in steps]
            self.assertEqual(len(returns), 11)
            means.append(sum(t - returns[i] for i, t in enumerate(returns[1:])) / 10_000_000)
        self.assertEqual(deepinfer.load(self.versions)[128]["host_ms"], median(means))
        self.assertNotEqual(min(means), median(means))

    def test_require_forward_before_previous_result_for_each_rank(self):
        files = deepinfer.files()
        rows = list(csv.DictReader(io.StringIO(files["deepinfer-host.csv"])))
        for rank in (0, 7):
            for step in (1, 12):
                with self.subTest(rank=rank, step=step):
                    changed = rows.copy()
                    changed[step] = dict(rows[step])
                    changed[step][f"r{rank}_forward_ns"] = rows[step - 1][f"r{rank}_ns"]
                    buf = io.StringIO()
                    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(changed)
                    with patch.object(deepinfer, "files", return_value={**files, "deepinfer-host.csv": buf.getvalue()}):
                        with self.assertRaisesRegex(ValueError, "missing ZOS overlap"):
                            deepinfer.load(self.versions)

    def test_serial_control_rejects_early_submission(self):
        files = deepinfer.files()
        rows = list(csv.DictReader(io.StringIO(files["deepinfer-host.csv"])))
        rows[3]["serial_r1_forward_ns"] = rows[2]["serial_r1_ns"]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
        with patch.object(deepinfer, "files", return_value={**files, "deepinfer-host.csv": buf.getvalue()}):
            with self.assertRaisesRegex(ValueError, "serial control overlaps"):
                deepinfer.load(self.versions)

    def test_device_uses_complete_historical_trials(self):
        rows = list(csv.DictReader(io.StringIO(deepinfer.files()["deepinfer-device.csv"])))
        self.assertEqual(len(rows), (6 * 3 + 4 * 6) * 10)
        published = deepinfer.load(self.versions)
        for batch in (8, 16, 32, 64, 128, 256):
            trials = []
            for group in range(1, 10 if batch <= 64 else 4):
                sample = [s for s in rows if int(s["batch"]) == batch and int(s["group"]) == group]
                self.assertEqual(len(sample), 10)
                trials.append(min(median(float(row[f"r{r}_ms"]) for row in sample) for r in range(8)))
            self.assertEqual(published[batch]["device_ms"], min(trials))

    def test_public_files_are_pinned_and_flat(self):
        data = deepinfer.files()
        self.assertEqual(set(data), {"deepinfer.md", "deepinfer.csv", "deepinfer.json",
                                     "deepinfer-host.csv", "deepinfer-device.csv"})
        self.assertEqual(json.loads(data["deepinfer.json"])["components"]["DeepInfer"], deepinfer.COMMIT)
        for name, text in data.items():
            with self.subTest(name=name):
                self.assertEqual(Path(name).name, name)
                self.assertEqual(reports.clean(text), text)
                self.assertNotIn("$LOCAL", text)
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "baselines"
            shutil.copytree(deepinfer._ROOT, copy)
            (copy / "unrelated.txt").write_text("ignore me")
            with patch.object(deepinfer, "_ROOT", copy):
                self.assertEqual(deepinfer.files(), data)
                for name in data:
                    file = copy / name
                    file.write_text(data[name] + " ")
                    with self.subTest(name=name), self.assertRaisesRegex(ValueError, "changed file"):
                        deepinfer.load(self.versions)
                    file.write_text(data[name])
                file.unlink()
                with self.assertRaisesRegex(ValueError, "regular file"):
                    deepinfer.files()
                file.symlink_to(copy / "deepinfer.json")
                with self.assertRaisesRegex(ValueError, "regular file"):
                    deepinfer.files()

    def test_recomputation_rejects_inconsistent_evidence(self):
        data = deepinfer.files()
        for name in ("deepinfer-host.csv", "deepinfer-device.csv"):
            lines = data[name].splitlines(keepends=True)
            for changed in (lines[:-1], lines + lines[-1:], [*lines[:2], lines[1], *lines[3:]]):
                with self.subTest(name=name), patch.object(
                    deepinfer, "files", return_value={**data, name: "".join(changed)}
                ), self.assertRaises(ValueError):
                    deepinfer.load(self.versions)
        for value in ("12.3038393", "9.53406572341919", "9.4873545"):
            stale = data["deepinfer.csv"].replace(value, "1.0")
            with self.subTest(value=value), patch.object(
                deepinfer, "files", return_value={**data, "deepinfer.csv": stale}
            ), self.assertRaisesRegex(ValueError, "summary mismatch"):
                deepinfer.load(self.versions)


if __name__ == "__main__":
    unittest.main()
