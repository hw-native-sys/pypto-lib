# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Local checks for the daily report boundary. No GitHub, allocator or hardware is required."""

import csv
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import daily
import publish
import reports
import select_run
from test_swimlane import steps


class DailyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_sanitization(self):
        text = reports.clean("host01  /data/users/alice/perf.log  /usr/bin/python", ["host01"])
        self.assertEqual(text, "[host]  $LOCAL  $LOCAL")
        for line in ("Bearer abc", "GH_TOKEN: abc", "task_20261218_123000", "/srv/other", "pid=125", "10.1.2.3",
                     "api_key=abc", "https://test:secret@github.com", "[ERROR] fail", "Traceback (most recent call last)"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                reports.clean(line)

    def test_comment_scope(self):
        (self.root / "comments.json").write_text('{"throughput": 123}')
        record = dict(id=123, user={"login": "lwDavid"}, issue_url=f"https://api.github.com/repos/{publish.REPO}/issues/2198",
                      body=reports.MARKER.format(suite="throughput") + "\nold")
        pr = dict(state="open", locked=False, head={"repo": {"full_name": publish.FORK}})
        for changes in ({"id": 124}, {"user": {"login": "other"}}, {"body": "unrelated"}, {"issue_url": "other"}):
            responses = [pr, {"login": "lwDavid"}, {**record, **changes}]
            with patch.object(publish, "api", side_effect=responses), self.assertRaises(ValueError):
                publish.target(self.root, "throughput")
        with patch.object(publish, "api", return_value={**pr, "state": "closed"}), self.assertRaises(ValueError):
            publish.target(self.root, "throughput")

    def test_tracking_sync_replaces_old_prompts_and_config_paths(self):
        source = self.root / "sources"
        home = self.root / "throughput"
        source.mkdir()
        home.mkdir()
        tools = self.root / "0.80"
        tools.mkdir()
        pins = dict.fromkeys(("pypto_lib", "pypto", "simpler", "pto_isa", "pypto_serving"), "a" * 40)
        resolved = {k: {"actual": v, "path": str(source / k), "status": "ok"} for k, v in pins.items()}
        (source / "latest.json").write_text(json.dumps(dict(pins, ptoas="0.80")))
        (source / "resolved.json").write_text(json.dumps(resolved))
        (self.root / "inputs.json").write_text(json.dumps(dict(
            checkpoint="model", throughput="packed", lowlat="native")))
        config = dict(dump=dict(prompts_file="old", question_only=True, sample_question="old"),
                      perf=dict(ep8_prompts_file="old"), paths=dict(snapshot_dir="old"))
        (home / "config.json").write_text(json.dumps(config))
        expected = reports.input_versions("throughput")
        bank = self.root / "datasets" / expected["dataset_id"]
        snap = self.root / "dataset_snapshots" / bank.name / expected["checkpoint_identity"] / "full_128k_r1"
        snap.mkdir(parents=True)
        (snap / "manifest.json").write_bytes(b"snapshot")
        expected["capture_manifest_sha256"] = hashlib.sha256(b"snapshot").hexdigest()
        env = dict(TRACK=str(self.root), V41_EVAL_SOURCES=str(source), V41_DRIVER_SHA="d" * 40,
                   ASCEND_HOME_PATH="cann-9.3.0")
        with patch.dict(os.environ, env), patch.object(select_run, "input_versions", return_value=expected), \
                patch.object(reports.dataset, "default_directory", return_value=bank), \
                patch.object(reports.dataset, "load", return_value={"dataset_id": bank.name}), \
                patch.object(select_run, "PTOAS_HOME", self.root):
            select_run.main()
            saved = json.loads((home / "config.json").read_text())
            self.assertEqual(saved["paths"]["snapshot_dir"], str(snap))
            self.assertEqual(saved["dump"]["dataset_dir"], str(bank))
            self.assertFalse(saved["dump"]["prompts_file"] or saved["dump"]["question_only"])
            self.assertIsNone(saved["dump"]["sample_question"])
            self.assertNotIn("ep8_prompts_file", saved["perf"])
            self.assertIn(str(bank), (self.root / "resolved.sh").read_text())
            (snap / "manifest.json").write_bytes(b"unapproved")
            with self.assertRaisesRegex(ValueError, "Unapproved"):
                select_run.main()

    def test_daily_isolation_and_no_duplicates(self):
        with patch.object(daily.shutil, "which", return_value="/bin/true"), \
                patch.object(daily, "measure", side_effect=[ValueError("incomplete sweep"), None]) as measure, \
                patch.object(daily.traceback, "print_exc"), patch.object(daily, "log"), \
                patch.object(sys, "argv", ["daily.py", "--state", str(self.root), "--version-mode", "fixed"]):
            mask = os.umask(0o077)
            try:
                self.assertEqual(daily.main(), 1)
                self.assertEqual(daily.main(), 0)
            finally:
                os.umask(mask)
            self.assertEqual([c.args[1] for c in measure.call_args_list], list(reports.SUITES))
            status, = self.root.glob("run/*/status.json")
            self.assertEqual(json.loads(status.read_text()), {"throughput": "failed: ValueError", "lowlat": "updated"})

    def test_shared_tracking_lock(self):
        tracking = self.root / "tracking"
        tracking.mkdir()
        lock = tracking / "latest.json"
        lock.write_text('{"pypto": "one"}')
        with patch.object(daily.shutil, "which", return_value="/bin/true"), patch.object(daily, "log"), \
                patch.object(daily, "measure") as measure, patch.object(daily, "run") as run, \
                patch.object(sys, "argv", ["daily.py", "--state", str(self.root)]):
            mask = os.umask(0o077)
            try:
                self.assertEqual(daily.main(), 0)
            finally:
                os.umask(mask)
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], ["bash", tracking / "sync.sh"])
            self.assertEqual([c.args[-1] for c in measure.call_args_list], ["latest", "latest"])
            lock.write_text('{"pypto": "two"}')
            saved, = self.root.glob("run/*/latest.json")
            self.assertEqual(json.loads(saved.read_text()), {"pypto": "one"})

    def test_sync_failure_never_runs_fixed(self):
        with patch.object(daily.shutil, "which", return_value="/bin/true"), patch.object(daily, "log"), \
                patch.object(daily, "measure") as measure, patch.object(daily, "run", side_effect=ValueError), \
                patch.object(daily.traceback, "print_exc"), patch.object(sys, "argv", ["daily.py", "--state", str(self.root)]):
            mask = os.umask(0o077)
            try:
                self.assertEqual(daily.main(), 1)
            finally:
                os.umask(mask)
            measure.assert_not_called()

    def test_compact_comments_link_to_detailed_reports(self):
        pins = {k: "a"*40 for k in ("driver", "pypto", "pypto_lib", "simpler", "pto_isa", "pypto_serving")}
        base = "https://github.com/example/repository/blob/" + "a"*40
        for suite, rows, title in (
            ("throughput", [(8, 64, 7., 8., 10.1234, "run_duration", 2., 4000., 3.25, 4, 9)], "高吞吐 · 128K · 等效 EP64"),
            ("lowlat", [("128K", 7., 8., 2., 500., 3.25, 0, 99)], "低延迟 · TP8 · Batch 1"),
        ):
            info = dict(**pins, cann="9.3", ptoas="0.80", **reports.input_versions(suite))
            for mode in ("fixed", "latest"):
                with self.subTest(suite=suite, mode=mode):
                    body = reports.comment(suite, rows, dict(info, version_mode=mode), base, 1_800_000_000)
                    heading, table, rest = body.split("\n\n", 2)
                    swimlanes, versions = rest.rsplit("\n\n", 1)
                    key = "B8" if suite == "throughput" else "128K"
                    stem = f"{base}/host-{key.lower()}"
                    self.assertEqual(
                        swimlanes,
                        "<details>\n<summary>Host 泳道图 · 展开查看所有场景</summary>\n\n"
                        f"**{key}** · [大图]({stem}.svg) · [Perfetto JSON]({stem}.json?raw=1)\n\n"
                        f"![{key} Host 泳道图]({stem}.svg?raw=1)\n\n</details>",
                    )
                    marker = reports.MARKER.format(suite=suite)
                    self.assertEqual(heading, f"{marker}\n### [{title} · 2027-01-15 16:00 北京时间 · 8 × A5]({base}/report.md)")
                    header, line, values = table.splitlines()
                    self.assertIn("步间隔 ms", header)
                    self.assertIn("3.250", values)
                    self.assertEqual(header.count("|"), line.count("|"))
                    self.assertEqual(header.count("|"), values.count("|"))
                    if suite == "throughput":
                        self.assertEqual(header, "| B/卡 | GB | AICore ms | Device ms | Host 端到端 ms/步 | 步间隔 ms | ms/token | tok/s/卡 |")
                        self.assertEqual(values, "| 8 | 64 | 7.0000 | 8.0000 | 10.1234 | 3.2500 | 2.0000 | 4,000.00 |")
                    else:
                        self.assertNotIn("Host 端到端", header)
                    parts = versions.split(" · ")
                    self.assertEqual(parts[-2:], ["CANN 9.3", "PTOAS 0.80"])
                    labels = ["pypto-lib", "PyPTO", "Simpler", "PTO ISA"]
                    if suite == "throughput" or mode == "latest":
                        labels.append("回放脚本")
                    for label, part in zip([*labels, "Serving", "KV 模型"], parts[:-2], strict=True):
                        self.assertRegex(part, rf"^\[{label} `[a-f0-9]{{8}}`\]"
                                         r"\(https://github\.com/\S+/commit/[a-f0-9]{40}\)$")
                    self.assertNotIn(info["dataset_id"][:12], body)
                    self.assertNotRegex(body, "题库|书摘|自然语言输入|旧输入|DeepInfer")
            with self.assertRaisesRegex(ValueError, "natural dataset"):
                reports.comment(suite, rows, dict(info, dataset_id="0" * 64), base, 1_800_000_000)

    def test_swimlanes_cover_every_decode_case_in_one_section(self):
        for suite, cases in (("throughput", reports.BATCHES), ("lowlat", ("16K", "128K"))):
            base = f"https://github.com/example/repository/blob/PREVIEW/{suite}"
            section = reports.comment_swimlanes(suite, cases, base)
            self.assertEqual(section.count("<details>"), 1)
            self.assertEqual(section.count("!["), len(cases))
            for case in cases:
                key = f"B{case}" if suite == "throughput" else case
                stem = f"{base}/host-{key.lower()}"
                self.assertIn(f"[大图]({stem}.svg)", section)
                self.assertIn(f"[Perfetto JSON]({stem}.json?raw=1)", section)
                self.assertIn(f"![{key} Host 泳道图]({stem}.svg?raw=1)", section)

    def test_daily_rejects_paced_sweep(self):
        report = self.root / "report"
        report.mkdir()
        (self.root / "ep64").mkdir()
        (self.root / "ep64/gb64.json").write_text('{"run_options":{"device_gap":"auto"}}')
        entries = [dict(per_rank_batch=b) for b in reports.BATCHES]
        (report / "summary.json").write_text(json.dumps(dict(
            report_id="daily", overall_status="COMPLETED", environment={"hostname": "host"},
            performance={"primary": entries, "skipped": []},
        )))
        (report / "summary.md").write_text("daily snapshot")
        (report / "summary.csv").write_text("batch\n8\n")
        with self.assertRaisesRegex(ValueError, "unpaced"):
            reports._throughput(self.root, {"snapshot_id": "snapshot"})

    def test_throughput_comment_uses_measured_host_timing(self):
        pins = dict.fromkeys(("driver", "pypto", "pypto_lib", "simpler", "pto_isa"), "a" * 40)
        info = dict(**pins, cann="9.3", ptoas="0.80", version_mode="latest", **reports.input_versions("throughput"))
        row = (8, 64, 7., 8., 9.1234, "result_interval", 2., 4000., 0.125, 9, 9)
        body = reports.comment("throughput", [row], info, "https://example.org", 1_800_000_000)
        self.assertIn("Host 结果间隔 ms/步", body)
        self.assertNotIn("Host 端到端", body)
        self.assertIn("| 9.1234 | 0.1250 |", body)
        other = (16, 128, 9., 10., 12., "run_duration", 2.5, 6400., 1., 0, 9)
        with self.assertRaisesRegex(ValueError, "Mixed Host timing"):
            reports.comment("throughput", [row, other], info, "https://example.org", 1_800_000_000)

    def test_lowlat_driver_selection_preserves_shared_lock(self):
        home = self.root / "lowlat"
        home.mkdir()
        pins = dict.fromkeys(("pypto_lib", "pypto", "simpler", "pto_isa", "ptoas", "pypto_serving"), "v")
        pins["pypto_serving"] = reports.input_versions("lowlat")["serving"]["pypto_serving"]
        lock = self.root / "latest.json"
        lock.write_text(json.dumps(pins))
        saved = self.root / "run.json"
        saved.write_text(json.dumps(pins))
        (self.root / "driver.sha").write_text("shared")
        releases = {str(self.root / "driver"): "shared", str(home / "driver"): "independent"}

        def git(*args):
            return releases[args[2]] if args[3] == "rev-parse" else ""

        def select(expected):
            data = dict(pins, driver=expected, version_mode="latest", **reports.input_versions("lowlat"))
            (home / "versions.json").write_text(json.dumps(data))
            return publish.tracking_revisions(home, "lowlat", saved)

        with patch.object(publish, "cmd", side_effect=git):
            self.assertEqual(select("shared")["driver"], "shared")
            (home / "driver.sha").write_text("independent")
            self.assertEqual(select("independent")["driver"], "independent")
            with self.assertRaisesRegex(ValueError, "component provenance"):
                select("shared")
            saved.write_text(json.dumps(dict(pins, simpler="changed")))
            with self.assertRaisesRegex(ValueError, "Components changed"):
                select("independent")

    def test_local_git_history(self):
        remote = self.root / "remote.git"
        subprocess.run(["git", "init", "--bare", "-q", remote], check=True)
        with patch.object(publish, "REMOTE", str(remote)):
            first = publish.git_publish(self.root, "throughput", {"report.md": "first"}, "2026-12-01")
            publish.git_publish(self.root, "lowlat", {"report.md": "second"}, "2026-12-01")
            latest = publish.git_publish(self.root, "throughput", {"report.md": "new"}, "2026-12-02")
        for rev, suite, text in ((first, "throughput", "first"), (latest, "throughput", "new"), (latest, "lowlat", "second")):
            self.assertEqual(publish.cmd("git", "show", f"{rev}:{suite}/report.md", cwd=remote), text)

    def test_cannot_schedule_or_publish_a_retired_dataset(self):
        for suite in reports.SUITES:
            versions = reports.input_versions(suite)
            reports.check_inputs(suite, versions)
            for field in versions:
                with self.subTest(suite=suite, field=field), self.assertRaises(ValueError):
                    reports.check_inputs(suite, {k: v for k, v in versions.items() if k != field})
            home = self.root / suite
            home.mkdir()
            (home / "versions.json").write_text("{}")
            with patch.object(daily, "target"), patch.object(daily, "run") as run:
                with self.assertRaisesRegex(ValueError, "natural dataset"):
                    daily.preflight(self.root, suite, self.root)
                run.assert_not_called()

    def test_lowlat_complete_pair(self):
        raw = self.root / "lowlat"
        raw.mkdir()
        (self.root / "lowlat.log").write_text("TP8 · real · A5\nReport · test\n")
        (raw / "report.md").write_text("# Measurement")
        csv_text = StringIO()
        csv.writer(csv_text).writerows([["prompt_tokens"], [16384], [16384], [131072], [131072]])
        (raw / "report.csv").write_text(csv_text.getvalue())
        versions = dict(pypto_lib="a", simpler="b", build_id="ready", **reports.input_versions("lowlat"))
        data = []
        for n in reports.CONTEXTS:
            clocks = ("aicore_wall_us", "device_wall_us")
            record = reports.dataset.snapshot_records()[str(n)]
            data.append(dict(tp=8, devices=list(range(8)), mode="real", stage="perf", prompt_tokens=n, warmup=10, rounds=100, rank=0,
                             request=0, temperature=0, seed=0, top_p=1, model_revision="a", simpler_commit="b",
                             checkpoint_identity=versions["checkpoint_identity"], build_id="ready",
                             snapshot_id=versions["snapshot_ids"][str(n)], dataset_id=versions["dataset_id"],
                             prompt_sha256=record["prompt_sha256"], capture_pins=record["capture_pins"],
                             serving_build=record["serving_build"], model_source_identity=record["model_source_identity"],
                             engram_storage="device", batch=1, verify_width=8, draft_tokens=7, fixed_accept=5,
                             runtime="host_build_graph", anchor=n, final_anchor=n+546, accepted_counts=[1]+[5]*109,
                             samples={name: [[1000]*7+[4000]]*100 for name in clocks},
                             summary={"accepted_tokens": 500, **{name: dict(fastest_rank_median_ms=1, tpot_ms=0.8)
                                                                for name in clocks}}))
        path = raw / "results.json"
        path.write_text(json.dumps(data))
        env = self.root / "env.sh"
        with self.assertRaisesRegex(ValueError, "routed layout"):
            reports.bundle("lowlat", raw, dict(versions, version_mode="latest"), env=env)
        with self.assertRaisesRegex(ValueError, "matching trace"):
            reports.bundle("lowlat", raw, versions, env=env)
        timings = {name: dict(steps=steps(100, 8), gap_ms=2.4, uncertainty_us=100, gaps_us=[[2400]*8]*99)
                   for name in ("16K", "128K")}
        with patch.object(reports, "collect", return_value=timings), patch("original_trace.originals", return_value={}):
            rows, files = reports.bundle("lowlat", raw, versions, env=env)
        self.assertEqual(rows[0], ("16K", 1.0, 1.0, 0.8, 1250.0, 2.4, 0, 99))
        self.assertEqual(len(files["host-gaps.csv"].splitlines()), 199)
        self.assertIn("device_gap_ms", files["report.csv"])
        self.assertIn(versions["dataset_id"][:12], files["report.md"])
        self.assertIn("[Per-rank gaps and Host deltas](host-gaps.csv)", files["report.md"])
        for case in ("16K", "128K"):
            self.assertIn(f"| {case} | 2.4000 | 0/99 |", files["report.md"])
            self.assertIn(f"![{case} Host swimlane](host-{case.lower()}.svg)", files["report.md"])
            self.assertIn(f"[Perfetto JSON](host-{case.lower()}.json)", files["report.md"])
        self.assertIn("<svg", files["host-128k.svg"])
        trace = json.loads(files["host-16k.json"])
        self.assertEqual(sum(e["ph"]=="X" for e in trace["traceEvents"]), 4000)
        for phase in ("s", "f"):
            edges = [e["id"] for e in trace["traceEvents"] if e["ph"] == phase]
            self.assertEqual(edges, list(range(1, 801)))
        self.assertEqual(json.loads(files["raw.json"])[1]["step_boundaries"], 99)
        for invalid in (data[:1], [data[0], dict(data[1], accepted_counts=[1]+[5]*107+[4, 6])],
                        [data[0], dict(data[1], fixed_accept=6, final_anchor=data[1]["anchor"]+655,
                                       accepted_counts=[1]+[6]*109,
                                       summary={"accepted_tokens": 600,
                                                **{name: dict(fastest_rank_median_ms=1, tpot_ms=400/600)
                                                   for name in ("aicore_wall_us", "device_wall_us")}})],
                        [{k: v for k, v in data[0].items() if k != "dataset_id"}, data[1]],
                        [dict(data[0], prompt_sha256=data[1]["prompt_sha256"]), data[1]],
                        [dict(data[0], capture_pins={}), data[1]],
                        [dict(data[0], snapshot_id="0"*32), data[1]],
                        [dict(data[0], dataset_id="a"*64), data[1]]):
            path.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                reports.bundle("lowlat", raw, versions, env=env)
        data_six = [
            dict(row, fixed_accept=6, final_anchor=row["anchor"] + 655, accepted_counts=[1] + [6] * 109,
                 summary={"accepted_tokens": 600,
                          **{name: dict(fastest_rank_median_ms=1, tpot_ms=400 / 600)
                             for name in ("aicore_wall_us", "device_wall_us")}})
            for row in data
        ]
        path.write_text(json.dumps(data_six))
        with patch.object(reports, "collect", return_value=timings), patch("original_trace.originals", return_value={}):
            rows_six, _ = reports.bundle("lowlat", raw, versions, env=env)
        self.assertAlmostEqual(rows_six[0][3], 400 / 600)
        self.assertAlmostEqual(rows_six[0][4], 1500.0)


if __name__ == "__main__":
    unittest.main()
