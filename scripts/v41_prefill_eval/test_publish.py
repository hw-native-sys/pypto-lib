# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU-only checks for prefill aggregation and comment ownership. All GitHub calls are mocked."""

import csv
from datetime import datetime
import importlib.util
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import prompt_bank as bank
import daily

# Load the sibling module even if another test suite imported its own publish.py first.
spec = importlib.util.spec_from_file_location("prefill_publish", Path(__file__).with_name("publish.py"))
publish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish)


def export(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PrefillPublication(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.state = self.work / "state"
        self.pins = {k: "a" * 40 for k in ("driver", "pypto_lib", "pypto", "simpler", "deepinfer", "pto_isa")}
        self.pins.update(
            date=datetime.now(publish.BEIJING).date().isoformat(), ptoas="0.80", private="SECRET"
        )
        self.root = self.work / "real-di"
        self.root.mkdir()
        self.enterContext(patch.object(bank, "CONTEXT", 16))
        ids = [[r] * bank.CONTEXT for r in range(8)]
        self.manifest = dict(
            dataset_id="d" * 64,
            records=[
                dict(question=f"private question {r}", answer=str((3 + r) % 10), input_sha256=bank.digest(row))
                for r, row in enumerate(ids)
            ],
            tokenizer_sha256="b" * 64,
        )
        self.enterContext(patch.object(bank, "MANIFEST_SHA", bank.digest(self.manifest)))
        (self.root / "dataset.json").write_bytes(bank.encode(self.manifest))
        for r, row in enumerate(ids):
            (self.root / ("fixed-input.json" if not r else f"prompt-{r}.json")).write_bytes(bank.encode(row))
        self.pins.update(dataset_id=self.manifest["dataset_id"], dataset_sha256=bank.MANIFEST_SHA)
        (self.work / "versions.json").write_text(json.dumps(self.pins))
        self.cases, self.samples, self.audit = [], [], []
        for n in (2048, 4096, 8192, 16384, 32768):
            draft = n <= 8192
            count = n // min(n, 4096)
            self.audit.append(
                dict(
                    tokens_per_rank=n,
                    context=131072,
                    requests_per_rank=count,
                    dflash=draft,
                    yoco_tokens_per_rank=140 * count,
                    pypto=True,
                    deepinfer=True,
                    aligned_ranks=8,
                    real_weight_layers=40,
                    history_restores=12,
                    dflash_stores_per_rank_per_step=3 if draft else 0,
                    route_audit_records=640,
                    pypto_task="SECRET",
                    prompts=[bank.identity(self.manifest, r) for r in range(8)],
                )
            )
            pto, di = 80 * n / 2048, 100 * n / 2048
            self.cases.append(
                dict(
                    tokens_per_rank=n,
                    dflash=draft,
                    pypto_max_rank_median_ms=pto,
                    deepinfer_max_rank_median_ms=di,
                    pypto_delta_pct=-20,
                    status="matched",
                )
            )
            for engine, ms in (("DeepInfer", di), ("PyPTO", pto)):
                # A different card is slowest each round. Per-rank medians would give a different result.
                for step, jitter in enumerate((1, -1, 2, 0, -2), 1):
                    for rank in range(8):
                        value = ms + jitter if rank == step else ms / 2
                        self.samples.append(
                            dict(
                                tokens_per_rank=n, engine=engine, round=step, rank=rank, device_span_ms=value
                            )
                        )
        export(self.work / "real-comparison.csv", self.cases)
        export(self.work / "real-samples.csv", self.samples)
        (self.work / "alignment-summary.json").write_text(json.dumps(self.audit))
        self.accuracy = dict(
            **bank.identity(self.manifest, 0),
            routing="natural",
            engram_checkpoint_rows=4436356,
            ranks=[
                dict(
                    rank=r,
                    pypto=dict(id=21, char="3"),
                    deepinfer=dict(id=21, char="3"),
                    **bank.identity(self.manifest, 0),
                )
                for r in range(8)
            ],
        )
        (self.work / "accuracy.json").write_text(json.dumps(self.accuracy))
        self.pr = dict(state="open", locked=False, head={"repo": {"full_name": publish.FORK}})
        self.owner = {"login": "lwDavid"}
        self.comment = dict(
            id=123,
            user=self.owner,
            issue_url=f"https://api.github.com/{publish.ISSUE}",
            body=publish.MARKER + "\nold",
        )

    def test_device_span_and_preview(self):
        self.pins["init_memref_patch"] = True
        (self.work / "versions.json").write_text(json.dumps(self.pins))
        with patch.object(publish, "api") as api:
            body = publish.render(self.work)
            api.assert_not_called()
        heading, table, versions = body.split("\n\n")
        title = f"### 整网 Prefill · EP8 · 128K · {self.pins['date']} · 8 × A5"
        self.assertEqual(heading, f"{publish.MARKER}\n{title}")
        self.assertEqual(len(table.splitlines()), len(publish.SIZES) + 2)
        for line in table.splitlines():
            self.assertRegex(line, r"^\|(?:[^|]+\|){8}$")
        *links, ptoas = versions.split(" · ")
        self.assertEqual(ptoas, "PTOAS 0.80")
        self.assertEqual(len(links), 6)
        for link in links:
            self.assertRegex(link, r"^\[[^\]]+ `a{8}`\]\(https://github.com/[^/]+/[^/]+/commit/a{40}\)$")
        report = publish.render(self.work, include_inputs=True)
        self.assertIn(table, report)
        self.assertIn("追新 · " + versions, report)
        self.assertIn("init_memref.patch", report)
        self.assertIn("2K | 1 × 2048 | 开 | 80.00 | 100.00 | -20.00% | 25,600 | 20,480", body)
        self.assertIn("32K | 8 × 4096 | 关 | 1280.00 | 1600.00", body)
        self.assertNotIn("SECRET", body)

    def test_16k_adapter_pin_is_visible(self):
        self.pins["writer_16k_driver"] = "c" * 40
        (self.work / "versions.json").write_text(json.dumps(self.pins))
        self.assertIn("16K 分阶段写入适配 `cccccccc`", publish.render(self.work))
        self.assertIn("c" * 40 + "/scripts/v41_prefill_eval/provision.py",
                      publish.render(self.work, include_inputs=True))
        self.pins["writer_16k_driver"] = "broken"
        (self.work / "versions.json").write_text(json.dumps(self.pins))
        with self.assertRaises(ValueError):
            publish.render(self.work)

    def test_accuracy(self):
        comment = publish.render(self.work)
        self.assertIn("首字符精度 · 通过", publish.render(self.work, include_inputs=True))
        self.accuracy["ranks"][1]["pypto"] = dict(id=22, char="4")
        self.accuracy["ranks"][0]["pypto"] = dict(id=99, char="3")
        data = self.work / "accuracy.json"
        data.write_text(json.dumps(self.accuracy))
        self.assertEqual(publish.render(self.work), comment)
        body = publish.render(self.work, include_inputs=True)
        self.assertIn("首字符精度 · 未通过", body)
        self.assertIn("首字符一致 7/8，首 token ID 一致 6/8", body)
        self.accuracy["ranks"][1]["pypto"] = dict(id=99, char=None)
        self.accuracy["ranks"][1]["deepinfer"] = dict(id=99, char=None)
        data.write_text(json.dumps(self.accuracy))
        self.assertIn("首字符一致 7/8", publish.render(self.work, include_inputs=True))
        for change in (
            {"routing": "forced"},
            {"engram_checkpoint_rows": 0},
            {"input_sha256": "0" * 64},
            {"ranks": self.accuracy["ranks"][:-1]},
        ):
            data.write_text(json.dumps(dict(self.accuracy, **change)))
            with self.assertRaises(ValueError):
                publish.render(self.work)
        data.unlink()
        with self.assertRaises(FileNotFoundError):
            publish.render(self.work)

    def test_daily_archive_verifies_all_inputs_and_rejects_changed_payload(self):
        dest = self.work / "archive"
        dest.mkdir()
        daily.save_logs(self.work, dest)
        body = publish.render(dest)
        report = publish.render(dest, include_inputs=True)
        self.assertIn("首字符精度 · 通过", report)
        self.assertIn("期望 `3`", report)
        self.assertNotIn(self.manifest["dataset_id"][:12], body)
        self.assertNotIn("private question", body)
        self.assertNotRegex(body, "首字符|期望|题库|题号|自然语言输入|旧输入")
        self.assertIn(self.manifest["dataset_id"], report)
        self.assertTrue(body.startswith(publish.MARKER + "\n"))
        (dest / "real-di/prompt-7.json").write_text("[]")
        with patch.object(publish, "api") as api, self.assertRaises(ValueError):
            publish.publish(dest, self.state)
        api.assert_not_called()

    def test_refuse_legacy_unpinned_or_mixed_results(self):
        with patch.object(publish, "api") as api:
            versions = self.work / "versions.json"
            for change in (
                dict(local_comparison=True),
                dict(comparison_arm="B"),
                dict(dataset_id="0" * 64),
                dict(dataset_sha256="0" * 64),
            ):
                versions.write_text(json.dumps(dict(self.pins, **change)))
                with self.assertRaises(ValueError):
                    publish.publish(self.work, self.state)
            versions.write_text(json.dumps(self.pins))
            self.audit[0]["prompts"].reverse()
            (self.work / "alignment-summary.json").write_text(json.dumps(self.audit))
            with self.assertRaises(ValueError):
                publish.publish(self.work, self.state)
            self.audit[0].pop("prompts")
            (self.work / "alignment-summary.json").write_text(json.dumps(self.audit))
            (self.root / "dataset.json").unlink()
            for key in ("dataset_id", "dataset_sha256"):
                self.pins.pop(key)
            versions.write_text(json.dumps(self.pins))
            with self.assertRaises(ValueError):
                publish.publish(self.work, self.state)
            api.assert_not_called()

    def test_incomplete_or_corrupt_samples(self):
        first = self.samples[0]
        for changed in (
            self.samples[1:],
            self.samples + [first],
            self.samples + [dict(first, rank=8)],
            [dict(first, device_span_ms="nan"), *self.samples[1:]],
            [dict(first, rank=8), *self.samples[1:]],
        ):
            export(self.work / "real-samples.csv", changed)
            with self.assertRaises(ValueError):
                publish.verify(self.work)

    def test_mixed_cases_or_failed_alignment(self):
        for change in (
            {"status": "incomplete"},
            {"dflash": False},
            {"pypto_delta_pct": 20},
            {"pypto_max_rank_median_ms": 40},
        ):
            export(self.work / "real-comparison.csv", [dict(self.cases[0], **change), *self.cases[1:]])
            with self.assertRaises(ValueError):
                publish.verify(self.work)
        export(self.work / "real-comparison.csv", self.cases)
        for change in (
            {"pypto": False},
            {"deepinfer": False},
            {"history_restores": 11},
            {"aligned_ranks": 7},
        ):
            audit = [dict(self.audit[0], **change), *self.audit[1:]]
            (self.work / "alignment-summary.json").write_text(json.dumps(audit))
            with self.assertRaises(ValueError):
                publish.verify(self.work)

    def test_stale_day_or_invalid_revision_never_contacts_github(self):
        with patch.object(publish, "api") as api:
            for change in ({"ptoas": "0.80\nSECRET"}, {"pypto": "short"}, {"date": "2001-01-01"}):
                (self.work / "versions.json").write_text(json.dumps(dict(self.pins, **change)))
                with self.assertRaises(ValueError):
                    publish.publish(self.work, self.state, create=True)
            (self.work / "versions.json").write_text(json.dumps(self.pins))
            os.utime(self.work / "real-samples.csv", (1, 1))
            with self.assertRaises(ValueError):
                publish.publish(self.work, self.state, create=True)
            api.assert_not_called()

    def _mock_bundle(self):
        (self.work / "publication").mkdir()
        self.enterContext(patch.object(publish, "artifacts", return_value={"report.md": b"fixture"}))
        self.enterContext(patch.object(publish, "upload", return_value="b" * 40))
        return publish.attach(publish.render(self.work), self.work, "b" * 40)

    def test_overnight_manual_upload_requires_a_fresh_completion(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            now = datetime(2026, 12, 25, 1, tzinfo=publish.BEIJING)
            names = ["pypto-real-" + size for size in ("2048", "4k", "8192", "16384", "32768")]
            names += ["natural/pypto-real-4k", "natural/real-di/real-4096"]
            for i, name in enumerate(names):
                folder = work / name
                folder.mkdir(parents=True)
                (folder / "task-id").write_text(f"task_20261224_230000_{i}")
                status = folder / "task-status"
                status.write_text("completed (exit=0)")
                os.utime(status, (now.timestamp(), now.timestamp()))
            (work / "accuracy.json").write_text("{}")
            os.utime(work / "accuracy.json", (now.timestamp(), now.timestamp()))
            pins = {"date": "2026-12-24"}
            self.assertEqual(publish.overnight_period(work, pins, now), "2026-12-24 23:00 至 2026-12-25 01:00")
            with self.assertRaises(ValueError):
                publish.overnight_period(work, pins, now.replace(hour=15))
            status.write_text("pending")
            with self.assertRaises(ValueError):
                publish.overnight_period(work, pins, now)

    def test_upload_only_keeps_comment_untouched(self):
        expected = self._mock_bundle()
        with patch.object(publish, "api") as api:
            self.assertEqual(publish.publish(self.work, self.state, upload_only=True), expected)
            api.assert_not_called()
        for key in ("2K", "4K", "8K", "16K", "32K", "accuracy"):
            self.assertIn("b" * 40 + f"/HostTrace-{key}.json", expected)

    def test_create_once_and_refresh_only_this_comment(self):
        body = self._mock_bundle()
        self.assertIn("| 4K | `3` | `3` / 8/8 | `3` / 8/8 | 8/8 |", body)
        for attachment in ("HostTrace.zip", "terminal.log", "report.md"):
            self.assertIn("b" * 40 + "/" + attachment, body)
        self.assertNotIn("SECRET", body)
        saved = dict(self.comment, body=body)
        other = dict(self.comment, id=456, body="<!-- pypto-lib-2198-lowlat -->\nold")
        responses = [self.pr, self.owner, [[other]], saved, saved]
        with patch.object(publish, "api", side_effect=responses) as api:
            url = publish.publish(self.work, self.state, create=True)
            api.assert_any_call(f"{publish.ISSUE}/comments", "POST", body)
            self.assertTrue(url.endswith("#issuecomment-123"))
        record = self.state / "comment-id"
        self.assertEqual(record.read_text().strip(), "123")
        for create in (False, True):
            responses = [self.pr, self.owner, self.comment, saved, saved]
            with patch.object(publish, "api", side_effect=responses) as api:
                publish.publish(self.work, self.state, create=create)
                writes = [c.args for c in api.call_args_list if len(c.args) > 1]
                self.assertEqual(writes, [(f"repos/{publish.REPO}/issues/comments/123", "PATCH", body)])
        record.unlink()
        with patch.object(
            publish, "api", side_effect=[self.pr, self.owner, [[other], [saved]], saved]
        ) as api:
            publish.publish(self.work, self.state, create=True)
            self.assertTrue(all(len(c.args) == 1 for c in api.call_args_list))
            self.assertEqual(record.read_text().strip(), "123")

    def test_no_creation_on_refresh_or_ambiguous_discovery(self):
        self._mock_bundle()
        for create, responses in (
            (False, [self.pr, self.owner]),
            (True, [self.pr, self.owner, [[self.comment, self.comment]]]),
            (True, [dict(self.pr, state="closed")]),
            (True, [self.pr, {"login": "other"}]),
        ):
            with patch.object(publish, "api", side_effect=responses), self.assertRaises(ValueError):
                publish.publish(self.work, self.state, create=create)

    def test_wrong_target_or_unconfirmed_patch(self):
        self._mock_bundle()
        self.state.mkdir()
        (self.state / "comment-id").write_text("123")
        for change in ({"id": 456}, {"body": "other"}, {"issue_url": "other"}, {"user": {"login": "other"}}):
            responses = [self.pr, self.owner, dict(self.comment, **change)]
            with patch.object(publish, "api", side_effect=responses), self.assertRaises(ValueError):
                publish.publish(self.work, self.state)
        responses = [
            self.pr,
            self.owner,
            self.comment,
            dict(self.comment, body=publish.render(self.work)),
            self.comment,
        ]
        with patch.object(publish, "api", side_effect=responses), self.assertRaises(ValueError):
            publish.publish(self.work, self.state)


if __name__ == "__main__":
    unittest.main()
