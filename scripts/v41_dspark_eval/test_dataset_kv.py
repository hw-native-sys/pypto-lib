# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU tests of dataset isolation, capture provenance and the two consumers."""

from copy import deepcopy
import hashlib
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.v41_dataset import dataset as prompts
from scripts.v41_dspark_eval import dataset_kv as kv, eval as high, public_cache, versions
from scripts.v41_dspark_eval.data_io import CACHE_POOL_NAMES
from scripts.v41_lowlat_eval import eval as low


class DatasetInputsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.site = self.root / "site"
        self.directory = self.site / "datasets" / ("a" * 64)
        self.identity = "b" * 64
        self.lock = self.root / "lock.json"
        for ctx in (
            patch.object(public_cache, "ROOT", self.site),
            patch.object(kv, "LOCK", self.lock),
            patch.object(prompts, "load", side_effect=self.load),
            patch.object(prompts, "default_directory", return_value=self.directory),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.length = 131072

    def load(self, directory, length):
        self.assertEqual(directory, self.directory)
        ids = [[i] * length for i in range(8)]
        return dict(dataset_id=self.directory.name, tokenizer_sha256="c" * 64, prompts=ids,
                    prompt_sha256=("d" if length == 16384 else "e") * 64,
                    hashes=[hashlib.sha256(json.dumps(row, separators=(",", ":")).encode()).hexdigest()
                            for row in ids])

    def capture(self, length):
        data = self.load(self.directory, length)
        sdir = kv.path_for(data["dataset_id"], self.identity, length)
        (sdir / "pools").mkdir(parents=True)
        cfg = dict(kv.binding(data), prompt_tokens=length, requests_per_rank=1, lm_head_tp=8,
                   checkpoint_identity=self.identity, engram_mode="device-full", temperature=0.0, top_p=1.0,
                   question_only=False, capture_pins={"pypto_lib": "f" * 40}, serving_build="1" * 64,
                   model_source_identity="2" * 64)
        manifest = dict(snapshot_id=f"{length:032x}", format="v41_dspark_snapshot_v1", world_size=8,
                        dump_config=cfg, pool_geometry=dict(prompt_tokens=length, requests_per_rank=1))
        (sdir / "manifest.json").write_text(json.dumps(manifest))
        for name in ("host_meta.pt", "dspark_state.pt", "reference_trace.pt"):
            (sdir / name).write_bytes(name.encode())
        for bank in CACHE_POOL_NAMES:
            for rank in range(8):
                (sdir / "pools" / f"{bank}.rank{rank}.lz4b").write_bytes(f"{bank} {rank} {length}".encode())
        lock = json.loads(self.lock.read_text()) if self.lock.exists() else {
            "format": "v41_dataset_snapshots_v1", "snapshots": {},
        }
        lock["snapshots"][str(length)] = kv.snapshot_record(sdir, data, self.identity, length)
        self.lock.write_text(json.dumps(lock))
        return sdir, manifest

    def test_dump_rejects_legacy_paths_and_changed_resume(self):
        out = self.root / "capture"
        def load(length):
            return kv.capture_inputs(self.directory, length, out, resumable=True)

        self.assertEqual(load(self.length), load(self.length))
        with self.assertRaises(ValueError):
            load(16384)
        with self.assertRaises(ValueError):
            kv.capture_inputs(self.directory, self.length, self.site / "snapshots", resumable=True)
        (out / "manifest.json").write_text("{}")
        with self.assertRaises(ValueError):
            load(self.length)
        parser = high.build_parser()
        args = parser.parse_args(["dump", "--dataset-dir", str(self.directory)])
        args.workdir = self.root
        with patch.object(high, "run_serving_dump") as dump:
            high._cmd_dump(args)
            self.assertEqual(Path(dump.call_args.kwargs["dataset_dir"]), self.directory)
            self.assertEqual(dump.call_args.kwargs["output_dir"], self.root / "snapshots/full_128k_r1")
        args.output_dir = self.root / "fresh"
        args.prompts_file = Path("legacy.txt")
        with self.assertRaisesRegex(ValueError, "other prompt"):
            high._cmd_dump(args)

    def test_capture_allows_launcher_log_directory(self):
        out = self.root / "capture-with-log"
        (out / "logs").mkdir(parents=True)
        kv.capture_inputs(self.directory, self.length, out, resumable=True)
        self.assertTrue((out / ".dataset-capture.json").is_file())

    def test_verified_producer_and_exact_device_input(self):
        data = self.load(self.directory, 16384)
        active = {key: dict(requested=v, actual=v, status="ok") for key, v in versions.DEFAULT_PINS.items()}
        with patch.object(versions, "active_versions", return_value=active):
            config = {"prompt_sha256": data["prompt_sha256"]}
            self.assertEqual(kv.capture_metadata(data, config)["capture_pins"], versions.DEFAULT_PINS)
            with self.assertRaises(ValueError):
                kv.capture_metadata(data, dict(prompt_sha256="0" * 64))
            active["simpler"]["status"] = "dirty"
            with self.assertRaises(ValueError):
                kv.capture_metadata(data, config)

    def test_cross_version_performance_only(self):
        path, manifest = self.capture(self.length)
        with (
            patch.object(high, "checkpoint_identity", return_value=self.identity),
            patch.object(high, "source_tree_identity", return_value="consumer"),
            patch.object(public_cache, "verified_consumer", return_value=True) as reviewed,
        ):
            self.assertTrue(high._compatible_snapshot(path, manifest, self.root))
            self.assertFalse(high._compatible_snapshot(None, manifest, self.root))
            reviewed.return_value = False
            self.assertFalse(high._compatible_snapshot(path, manifest, self.root))
        high._check_request_config(dict(dataset_dir=self.directory), manifest, performance=True)
        high._check_request_config({}, manifest, performance=True)
        high._check_request_config({}, manifest, performance=False)
        legacy = deepcopy(manifest)
        legacy["dump_config"].pop("dataset_id")
        with self.assertRaises(ValueError):
            high._check_request_config(dict(dataset_dir=self.directory), legacy, performance=True)
        self.assertFalse(high._compatible_snapshot(None, legacy, self.root))

    def test_default_and_private_natural_replay(self):
        selected, manifest = self.capture(self.length)
        parser = high.build_parser()
        cfg = high.default_config_template(workdir=self.root)
        self.assertEqual(cfg["dump"]["dataset_dir"], str(self.directory))
        for command in ("prepare", "dump", "accuracy", "perf", "run"):
            options = high._dump_options(parser.parse_args([command]), {})
            self.assertEqual(options["dataset_dir"], str(self.directory))
        self.assertEqual(public_cache.snapshot(self.identity), selected)
        private = Path(cfg["paths"]["snapshot_dir"])
        with (
            patch.object(high, "snapshot_ready", return_value=True),
            patch.object(high, "checkpoint_identity", return_value=self.identity),
            patch.object(high, "source_tree_identity", return_value="consumer") as source,
            patch.object(public_cache, "verified_consumer", return_value=True),
        ):
            for perf_only in (True, False):
                args = parser.parse_args(["run"])
                path = high._snapshot_input(args, cfg, self.root, self.root, perf_only=perf_only)
                self.assertEqual(path, selected if perf_only else private)
            source.return_value = manifest["dump_config"]["model_source_identity"]
            self.assertTrue(high._compatible_snapshot(private, manifest, self.root, performance=False))
            self.assertTrue(high._compatible_snapshot(selected, manifest, self.root, performance=False))
            old = deepcopy(manifest)
            old["dump_config"].pop("dataset_id")
            self.assertFalse(high._compatible_snapshot(selected, old, self.root))
            with self.assertRaises(ValueError):
                high._check_request_config({}, old, performance=False)

    def test_native_bank_uses_every_book_per_rank(self):
        args = high.build_parser().parse_args(["dump", "--ep8-perf"])
        args.workdir = self.root
        with patch.object(high, "run_serving_dump") as dump:
            high._cmd_dump(args)
            self.assertEqual(Path(dump.call_args.kwargs["dataset_dir"]), self.directory)
            self.assertEqual(dump.call_args.kwargs["requests_per_rank"], 8)
        data = kv.dataset(self.directory, 16384, requests_per_rank=8)
        self.assertEqual(len(data["prompts"]), 64)
        digest = hashlib.sha256()
        for rank in range(8):
            for slot in range(8):
                ids = data["prompts"][rank * 8 + slot]
                self.assertEqual(ids[0], (rank + slot) % 8)
                digest.update(struct.pack("<16384i", *ids))
        self.assertEqual(digest.hexdigest(), data["prompt_sha256"])
        out = self.root / "ep8"
        kv.capture_inputs(self.directory, 16384, out, resumable=True, requests_per_rank=8)
        with self.assertRaises(ValueError):
            kv.capture_inputs(self.directory, 16384, out, resumable=True)

    def test_lock_rejects_modified_prompt_pool_and_state(self):
        path, manifest = self.capture(self.length)
        self.assertEqual(kv.verified_snapshot(self.directory, self.identity, self.length)[0], path)
        forged = deepcopy(manifest)
        forged["dump_config"]["dataset_id"] = "0" * 64
        with self.assertRaises(ValueError):
            kv.verified_snapshot(self.directory, self.identity, self.length, manifest=forged)
        for file in (path / "manifest.json", path / "host_meta.pt", next((path / "pools").iterdir())):
            raw = file.read_bytes()
            file.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                kv.verified_snapshot(self.directory, self.identity, self.length)
            file.write_bytes(raw)

    def test_lowlat_requires_two_separately_bound_lengths(self):
        expected = [self.capture(n)[0] for n in kv.LENGTHS]
        args = low.parser().parse_args(["prepare", "--dataset-dir", str(self.directory)])
        self.assertEqual(low._snapshots(args, self.root, self.identity), expected)
        plan = dict(dataset_id=self.directory.name, checkpoint_identity=self.identity,
                    cases=[dict(row, rank=0, request=0)
                           for row in json.loads(self.lock.read_bytes())["snapshots"].values()])
        low._check_dataset_plan(plan, self.directory)
        low._check_dataset_plan(plan, None)
        self.assertEqual(low._snapshots(low.parser().parse_args(["prepare"]), self.root, self.identity), expected)
        plan["cases"][0]["snapshot_id"] = plan["cases"][1]["snapshot_id"]
        with self.assertRaises(ValueError):
            low._check_dataset_plan(plan, self.directory)


class ReviewedSnapshots(unittest.TestCase):
    def test_locks_cover_both_released_banks(self):
        release = prompts.release()
        lock = json.loads(kv.LOCK.read_bytes())
        self.assertEqual(lock["format"], "v41_dataset_snapshots_v1")
        records = lock["snapshots"]
        self.assertEqual(set(records), set(release["contexts"]))
        self.assertEqual(len({row["snapshot_id"] for row in records.values()}), 2)
        self.assertEqual(len({row["checkpoint_identity"] for row in records.values()}), 1)
        expected = {"host_meta.pt", "dspark_state.pt", "reference_trace.pt"}
        expected.update(
            f"pools/{pool}.rank{rank}.lz4b" for pool in CACHE_POOL_NAMES for rank in range(8)
        )
        for length, row in records.items():
            with self.subTest(length=length):
                self.assertEqual(row["dataset_id"], prompts.default_directory().name)
                self.assertEqual(row["prompt_tokens"], int(length))
                self.assertEqual(row["prompt_sha256"], release["contexts"][length]["prompt_sha256"])
                self.assertEqual(set(row["files"]), expected)
                for digest in [row["manifest_sha256"], *row["files"].values()]:
                    self.assertRegex(digest, r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
