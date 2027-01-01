# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise pair verification with small synthetic CPU-only reports."""

import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.v41_dataset import compare as c

SHA = "a" * 64
PINS = dict.fromkeys(("pypto_lib", "pypto", "simpler", "pto_isa", "pypto_serving"), "b" * 40)
PINS["ptoas"] = "0.80"


def save(path, value):
    path.write_text(json.dumps(value))


def snapshot(new, length):
    row = dict(snapshot_id=c.LEGACY[length], version_mode="latest", model_source_identity=SHA)
    if new:
        release = c.dataset.release()
        row.update(
            snapshot_id=f"{length:032x}",
            dataset_id=c.dataset._identity(release),
            prompt_sha256=release["contexts"][str(length)]["prompt_sha256"],
        )
    return row


def high(root, new):
    env = dict(
        version_mode="latest",
        pins={k: dict(requested=v, actual=v, status="ok") for k, v in PINS.items()},
        repos=dict(suite=dict(commit="c" * 40, dirty=False)),
    )
    env["pins"]["simpler"]["native_commit"] = PINS["simpler"]
    (root / "ep64").mkdir()
    for b in c.BATCHES:
        data = snapshot(new, 131072)
        data.setdefault("prompt_sha256", c.OLD_PROMPT)
        data.update(
            status="measured",
            ep_mode=64,
            physical_ep=8,
            equivalent_ep=True,
            eplb=True,
            per_rank_batch=b,
            compiled_per_rank_batch=b,
            global_batch=8 * b,
            routing_mode="balanced",
            context_tokens=131072,
            batch_unit="per_card",
            engram_mode="device-full",
            warmup=3,
            rounds=10,
            lm_head_tp=1,
            accept_control=True,
            target_accept_rate=3.5,
            measured_accept_rate=3.5,
            planned_accept_rate=3.5,
            verified_requests=8 * b,
            decode_calls_per_step=1,
            measured_active_width=4,
            per_rank_verify_rows=b * 4,
            synthetic_weights=False,
            zero_engram=False,
            timing_source="aicore_wall_us",
            weight_bank_size=40,
            draft_weight_bank_size=3,
            snapshot_requests_per_rank=1,
            packed_routed_weights=True,
            target_local_physical_slots=7,
            draft_local_physical_slots=3,
            target_logical_experts=48,
            draft_logical_experts=16,
            run_options=dict(synthetic_kv=False, start_pos=131072, enable_chip_swimlane=0),
            environment=env,
            devices=list(range(8)),
            input_identity=SHA,
            environment_identity=SHA,
            checkpoint_identity=SHA,
            strace=dict(
                source="aicore_wall_us",
                per_rank_raw_us={str(j): [900] * 10 for j in range(8)},
                device_wall_per_rank_median_ms={str(j): 1 + j / 10 for j in range(8)},
                per_rank_dispatches_per_round={str(j): [1] * 10 for j in range(8)},
            ),
        )
        save(root / "ep64" / f"gb{8 * b}.json", data)


def low(root, new, accept=5):
    records = []
    for i, n in enumerate(c.scenario.CONTEXTS):
        v = 1320 if new else 1200
        samples = dict(aicore_wall_us=[[900] * 8] * 100, device_wall_us=[[v] * 7 + [2 * v]] * 100)
        row = dict(
            **snapshot(new, n),
            **c.scenario.scenario_fields(accept),
            format=c.scenario.RESULT,
            stage="perf",
            warmup=10,
            rounds=100,
            steps=110,
            rank=0,
            request=0,
            temperature=0,
            top_p=1,
            seed=0,
            engram_storage="device",
            case_index=i,
            model_revision=PINS["pypto_lib"],
            simpler_commit=PINS["simpler"],
            pins=PINS,
            accepted_counts=[1] + [accept] * 109,
            prompt_tokens=n,
            anchor=n + 1,
            final_anchor=n + 1 + 1 + 109 * accept,
            limit=n + 889,
            step_digests=[SHA] * 110,
            devices=list(range(8)),
            build_id=SHA,
            checkpoint_identity=SHA,
            weight_id=SHA,
            converter=SHA,
            accuracy=None,
            samples=samples,
            summary=c.summarize(samples, [accept] * 100),
        )
        records.append(row)
    save(root / "results.json", records)
    with (root / "host-gaps.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case",
                "from_step",
                "to_step",
                *[f"r{j}_gap_us" for j in range(8)],
                "max_gap_us",
                "next_submit_minus_last_complete_us",
            ]
        )
        for key in ("16K", "128K"):
            for i in range(1, 100):
                writer.writerow([key, i, i + 1, *([123] * 7), 400, 400, -50])


def pre(root, new):
    pins = dict(PINS, driver=("f" if new else "c") * 40, deepinfer="e" * 40, manifest_sha256=SHA)
    manifest = c.prompt_manifest()
    if new:
        pins.update(dataset_id=manifest["dataset_id"], dataset_sha256=c.digest(manifest))
    save(root / "versions.json", pins)
    meta = c.identity(manifest, 0) if new else {}
    char = meta.get("expected_char", "4")
    piece = dict(char=char, id=int(char) + 18)
    ranks = [dict(rank=j, pypto=piece, deepinfer=piece, **meta) for j in range(8)]
    save(
        root / "accuracy.json",
        dict(
            routing="natural",
            engram_checkpoint_rows=55,
            ranks=ranks,
            **(meta or dict(input_sha256=c.INPUT_SHA)),
        ),
    )
    with (root / "real-comparison.csv").open("w") as table, (root / "real-samples.csv").open("w") as raw:
        csv.writer(table).writerow(
            [
                "tokens_per_rank",
                "dflash",
                "deepinfer_max_rank_median_ms",
                "pypto_max_rank_median_ms",
                "pypto_delta_pct",
                "status",
            ]
        )
        csv.writer(raw).writerow(["tokens_per_rank", "engine", "round", "rank", "device_span_ms"])
        for n in c.SIZES:
            csv.writer(table).writerow([n, n <= 8192, 100, 90, -10, "matched"])
            for engine, d in (("DeepInfer", 100), ("PyPTO", 90)):
                for i in range(1, 6):
                    for j in range(8):
                        csv.writer(raw).writerow([n, engine, i, j, d - j + i - 3])


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.pair = [self.base / "old", self.base / "new"]
        for path in self.pair:
            path.mkdir()
        self.dest = self.base / "summary"
        lock = self.base / "local-lock.json"
        records = {
            str(n): dict(**snapshot(True, n), checkpoint_identity=SHA, prompt_tokens=n)
            for n in c.scenario.CONTEXTS
        }
        save(lock, dict(format="v41_dataset_snapshots_v1", snapshots=records))
        patched = patch.object(c, "LOCK", lock)
        patched.start()
        self.addCleanup(patched.stop)

    def test_compare_and_retest_is_advisory(self):
        for i, p in enumerate(self.pair):
            low(p, i)
        args = ["--out", str(self.dest), "--lowlat", *map(str, self.pair)]
        self.assertEqual(c.main(args), 0)
        result = json.loads((self.dest / "summary.json").read_text())["suites"]
        self.assertEqual(result["prefill"]["status"], "not_measured")
        m = result["lowlat"]["changes"]["16K"]
        self.assertEqual(m["device_ms"]["old"], 1.2)
        self.assertEqual(m["device_gap_ms"]["old"], 0.4)
        self.assertEqual(m["host_delta_ms"]["old"], -0.05)
        self.assertEqual(m["p99_ms"]["old"], 2.4)
        self.assertAlmostEqual(m["group_tpot_ms"]["old"], 0.48)
        self.assertTrue(m["device_ms"]["retest"])
        self.assertEqual(c.main([*args, "--threshold-pct", "20"]), 0)
        self.assertNotIn("| 复测 |", (self.dest / "summary.md").read_text())
        path = self.pair[1] / "results.json"
        records = json.loads(path.read_text())
        records[-1]["samples"]["device_wall_us"].pop()
        save(path, records)
        self.assertEqual(c.compare("lowlat", self.pair, 5)["status"], "invalid")
        low(self.pair[0], False, accept=6)
        low(self.pair[1], True, accept=6)
        pair_six = c.compare("lowlat", self.pair, 5)
        self.assertEqual(pair_six["status"], "compared")
        self.assertAlmostEqual(pair_six["changes"]["16K"]["group_tpot_ms"]["old"], 0.4)
        low(self.pair[0], False, accept=5)
        mismatch = c.compare("lowlat", self.pair, 5)
        self.assertEqual(mismatch["status"], "incompatible")
        self.assertIn("fixed_accept", mismatch["different"])

    def test_reject_mixed_host_and_input_evidence(self):
        for i, p in enumerate(self.pair):
            low(p, i)
        old, new = self.pair
        path = new / "host-gaps.csv"
        data = path.read_text().splitlines()
        path.write_text("\n".join(data[:-1]))
        self.assertEqual(c.compare("lowlat", self.pair, 5)["status"], "invalid")
        path.unlink()
        pair = c.compare("lowlat", self.pair, 5)
        self.assertEqual(pair["status"], "compared")
        self.assertNotIn("host_delta_ms", pair["changes"]["128K"])
        save(c.LOCK, dict(format="v41_dataset_snapshots_v1", snapshots={}))
        self.assertEqual(c.compare("lowlat", self.pair, 5)["status"], "invalid")

    def test_throughput_requires_every_dispatch_and_device_median(self):
        high(self.pair[0], False)
        high(self.pair[1], True)
        path = self.pair[1] / "verified-traces.csv"
        with path.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["per_card", "global_batch", "step", "rank", "device", "aicore_wall_us", "device_wall_us"]
            )
            for b in c.BATCHES:
                for i in range(1, 11):
                    for j in range(8):
                        writer.writerow([b, 8 * b, i, j, j, 900, 1000 + 100 * j])
        self.assertTrue(c.compare("throughput", self.pair, 5)["new"]["device_samples"])
        row = self.pair[1] / "ep64/gb64.json"
        original = json.loads(row.read_text())
        original["strace"]["device_wall_per_rank_median_ms"]["6"] = 22
        save(row, original)
        self.assertEqual(c.compare("throughput", self.pair, 5)["status"], "invalid")
        path.unlink()
        original["strace"]["per_rank_dispatches_per_round"]["7"] = [1] * 9
        save(row, original)
        self.assertEqual(c.compare("throughput", self.pair, 5)["status"], "invalid")

    def test_reject_paced_throughput(self):
        high(self.pair[0], False)
        high(self.pair[1], True)
        path = self.pair[1] / "ep64/gb64.json"
        data = json.loads(path.read_text())
        save(path, dict(data, device_gap="auto"))
        self.assertEqual(c.compare("throughput", self.pair, 5)["status"], "invalid")

    def test_throughput_pins_and_provenance(self):
        for i, p in enumerate(self.pair):
            high(p, i)

        def check():
            return c.compare("throughput", self.pair, 5)

        changes = check()["changes"]
        self.assertEqual(changes["B256"]["device_ms"]["new"], 1.0)
        self.assertEqual(changes["B256"]["per_card_tokens_per_s"]["new"], 896000.0)
        self.assertEqual(changes["B8"]["per_card_tokens_per_s"]["new"], 28000.0)
        for path in self.pair[1].glob("ep64/*.json"):
            data = json.loads(path.read_text())
            data["environment"]["pins"]["pypto"].update(actual="e" * 40, requested="e" * 40)
            save(path, data)
        self.assertEqual(check()["status"], "incompatible")
        path = self.pair[1] / "ep64/gb64.json"
        data = json.loads(path.read_text())
        data["prompt_sha256"] = c.OLD_PROMPT
        save(path, data)
        self.assertEqual(check()["status"], "invalid")

    def test_prefill_answers_and_failed_measurements(self):
        pre(self.pair[0], False)
        args = ["--out", str(self.dest), "--prefill", *map(str, self.pair)]
        self.assertEqual(c.main(args), 1)
        self.assertIn("未实测", (self.dest / "summary.md").read_text())
        pre(self.pair[1], True)
        self.assertEqual(c.main(args), 0)
        result = c.compare("prefill", self.pair, 5)
        self.assertEqual(result["old"]["accuracy"]["expected"], "4")
        self.assertEqual(result["new"]["accuracy"]["expected"], "3")
        self.assertAlmostEqual(result["changes"]["32K"]["pypto_delta_pct"]["new"], -10)
        path = self.pair[1] / "accuracy.json"
        data = json.loads(path.read_text())
        data["ranks"][1]["pypto"] = dict(char="4", id=22)
        save(path, data)
        result = c.compare("prefill", self.pair, 5)
        self.assertEqual(result["status"], "accuracy_mismatch")
        self.assertEqual(result["new"]["accuracy"]["pypto"]["hits"], 7)
        data["expected_char"] = "4"
        save(path, data)
        self.assertEqual(c.compare("prefill", self.pair, 5)["status"], "invalid")
        pre(self.pair[1], True)
        path = self.pair[1] / "real-samples.csv"
        with path.open("a") as fp:
            fp.write("2048,PyPTO,1,0,20\n")
        self.assertEqual(c.compare("prefill", self.pair, 5)["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
