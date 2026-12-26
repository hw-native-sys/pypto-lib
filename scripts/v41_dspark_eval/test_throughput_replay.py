# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for Host slot reuse in the throughput replay."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.v41_dspark_eval import eval as driver
from scripts.v41_dspark_eval.runtime import HOST_STEP_OUTPUT_NAMES, StandaloneDSparkSession, _host_replay_slots


def _session(pipelined):
    session = StandaloneDSparkSession.__new__(StandaloneDSparkSession)
    session.compiled, session.run_config, session.worker = object(), object(), Mock()
    names = HOST_STEP_OUTPUT_NAMES | {"slot_ids", "forced_accept_counts"}
    session.host_buffers = {
        name: torch.zeros((8, 2), dtype=torch.int32).share_memory_() for name in names
    }
    for name in ("moe_num_tokens", "attention_num_tokens"):
        session.host_buffers[name] = torch.full((8,), 32, dtype=torch.int32).share_memory_()
    session.host_slots = _host_replay_slots(session.host_buffers, pipelined)
    session.device_buffers = {"state_meta": object()}
    session.param_names = ["slot_ids", "state_meta", "forced_accept_counts", "accepted_counts", "active_widths"]
    session._slot_args = tuple(session._assemble_bound_args(slot) for slot in session.host_slots)
    return session


class ThroughputReplayTest(unittest.TestCase):
    def test_group_rejects_unequal_rank_counts_before_dispatch(self):
        for name in ("attention_num_tokens", "moe_num_tokens"):
            session = _session(True)
            session.host_buffers[name][-1] -= 4
            with self.assertRaisesRegex(ValueError, name):
                session.submit_step(1)
            session.worker.submit.assert_not_called()

    def test_only_mutable_host_arguments_are_duplicated(self):
        session = _session(True)
        first, second = session.host_slots
        self.assertEqual(set(second), HOST_STEP_OUTPUT_NAMES | {"forced_accept_counts"})
        for name, tensor in second.items():
            self.assertTrue(tensor.is_shared())
            self.assertNotEqual(tensor.data_ptr(), first[name].data_ptr())
        for args, slot in zip(session._slot_args, session.host_slots, strict=True):
            self.assertIs(args[0], first["slot_ids"])
            self.assertIs(args[1], session.device_buffers["state_meta"])
            self.assertIs(args[2], slot["forced_accept_counts"])
            self.assertIs(args[3], slot["accepted_counts"])
            self.assertIs(args[4], slot["active_widths"])

    @patch.object(driver, "LOG")
    def test_delayed_results_and_padding(self, log):
        log.text.side_effect = lambda _, en: en
        session = _session(True)
        plan = torch.tensor([1, 2, 3, 4, 3], dtype=torch.int32)[:, None, None].expand(-1, 8, 1)
        retired = []

        def submit(program, ids, state, forced, counts, widths, *, config):
            index = session.worker.submit.call_count - 1
            self.assertIs(program, session.compiled)
            self.assertIs(state, session.device_buffers["state_meta"])
            self.assertIs(counts, session.host_slots[index % 2]["accepted_counts"])
            self.assertIs(forced, session.host_slots[index % 2]["forced_accept_counts"])
            self.assertEqual(retired, list(range(index if index < 2 else index - 1)))

            def result():
                self.assertTrue(torch.equal(forced[:, :1], plan[index]))
                self.assertFalse(forced[:, 1].any())
                counts.copy_(forced)
                widths[:, 0].fill_(driver.DECODE_SEQ)
                forced[:, 1].fill_(-1)
                retired.append(index)

            return SimpleNamespace(result=result)

        session.worker.submit.side_effect = submit
        samples = [t * 1_000_000_000 for t in [0, 1, 2, 4, 7, 11]]
        with patch("scripts.v41_dspark_eval.replay.monotonic_ns", side_effect=samples):
            timings, accepted, widths, results = driver._replay_perf(session, plan, warmup=2)
        self.assertEqual(results, samples[1:])
        self.assertEqual(timings, [2000, 3000, 4000])
        self.assertEqual(accepted, [3, 4, 3])
        self.assertEqual(widths, [driver.DECODE_SEQ] * 3)
        self.assertEqual(retired, list(range(5)))
        session.worker.run.assert_not_called()

    def test_fixed_replay_checks_every_step_synchronously(self):
        session = _session(False)
        self.assertEqual(len(session.host_slots), 1)
        session.host_buffers["active_widths"].fill_(driver.DECODE_SEQ)
        plan = torch.ones((1, 8, 1), dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "acceptance diverged"):
            driver._replay_perf(session, plan, warmup=0)
        session.worker.run.assert_called_once()
        session.worker.submit.assert_not_called()

    def test_cli_and_config(self):
        parser = driver.build_parser()
        for command in ("perf", "run"):
            for flags, expected in (([], None), (["--device-gap"], "auto"), (["--device-gap", "0"], "off"),
                                    (["--device-gap", "1.5"], "1.5")):
                args = parser.parse_args([command, *flags])
                self.assertEqual(args.device_gap, expected)
                value = driver._option(args, {"device_gap": 2}, "device_gap", "off")
                self.assertEqual(driver.parse_device_gap(value), expected or "2.0")
        self.assertFalse(hasattr(parser.parse_args(["prepare"]), "device_gap"))

    @patch.object(driver, "LOG")
    def test_gap_preserves_feedback_and_host_intervals(self, log):
        log.text.side_effect = lambda _, en: en
        plan = torch.tensor([3, 4, 3, 4], dtype=torch.int32)[:, None, None].expand(-1, 8, 1)
        for pipelined in (True, False):
            session = _session(pipelined)
            clock = 0

            def delay(seconds):
                nonlocal clock
                clock += round(1e9 * seconds)

            def step(program, ids, state, forced, counts, widths, *, config):
                def result():
                    nonlocal clock
                    clock += 2_000_000
                    counts.copy_(forced)
                    widths[:, 0].fill_(driver.DECODE_SEQ)
                if pipelined:
                    return SimpleNamespace(result=result)
                result()

            session.worker.submit.side_effect = session.worker.run.side_effect = step
            with patch("scripts.v41_dspark_eval.replay.sleep", delay), \
                    patch("scripts.v41_dspark_eval.replay.monotonic_ns", lambda: clock), \
                    patch.object(driver.time, "monotonic_ns", lambda: clock):
                times, rates, widths, ready = driver._replay_perf(session, plan, 1, gap=driver.ReplayGap(1, 3))
            self.assertEqual(times, [5.0] * 3)
            self.assertEqual(ready, [2_000_000, 7_000_000, 12_000_000, 17_000_000])
            self.assertEqual(rates, [4, 3, 4])
            self.assertEqual(widths, [4.0] * 3)
            self.assertEqual(session.worker.submit.call_count, 4 if pipelined else 0)
            self.assertEqual(session.worker.run.call_count, 0 if pipelined else 4)

    def test_pacing_in_reports_and_resume(self):
        row = dict(
            global_batch=64, per_rank_batch=8, per_rank_verify_rows=32, ep_mode=64, eplb=True,
            verified_requests=64, compiled_per_rank_batch=8, decode_calls_per_step=1,
            engram_mode="device-full", batch_unit="per_card", routing_mode="balanced",
            mtp_pool_rows_per_rank=195, measured_active_width=4, accept_control=True,
            target_accept_rate=3.5, planned_accept_rate=3.5, measured_accept_rate=3.5,
            timing_source="aicore_wall_us", slowest_rank_median_ms=7, fastest_rank_median_ms=6,
            warmup=3, rounds=10, run_identity="fixture", host_wall_median_ms=12,
            strace={"per_rank_dispatches_per_round": {str(i): [1] * 10 for i in range(8)},
                    "device_wall_per_rank_median_ms": {str(i): 8.0 for i in range(8)}},
        )
        paced = dict(row, device_gap="3.0", gap_burst_steps=1, gap_pause_ms=3.0, replay_mode="paced_single",
                     host_buffer_slots=2,
                     host_timing="result_interval", host_step_mean_ms=12.5, run_options={"device_gap": "3.0"})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "raw.json"
            driver.save_json(cache, paced)
            self.assertIsNone(driver._resume_result(cache, "fixture"))
            self.assertEqual(driver._resume_result(cache, "fixture", "3.0"), paced)
            with self.assertRaisesRegex(ValueError, "matching device gap"):
                driver.generate_timestamped_report(root, provenance={}, perf_results=[paced],
                                                   compare_perf_results=[row])
            with self.assertRaisesRegex(ValueError, "Mixed device gap"):
                driver._check_sweep([row, paced])
            with self.assertRaisesRegex(ValueError, "gap schedule"):
                driver._check_sweep([dict(paced, gap_pause_ms=0)])
            with self.assertRaisesRegex(ValueError, "Device wall"):
                driver._check_sweep([dict(paced, timing_source="host_wall_ms")])
            auto = dict(paced, device_gap="auto", gap_burst_steps=0, gap_pause_ms=0.0,
                        replay_mode="ordered_two_inflight", run_options={"device_gap": "auto"})
            fixed = dict(auto, host_buffer_slots=1, replay_mode="synchronous")
            with self.assertRaisesRegex(ValueError, "different paced submission modes"):
                driver.generate_timestamped_report(root, provenance={}, perf_results=[auto],
                                                   compare_perf_results=[fixed])
            paths = driver.generate_timestamped_report(root, provenance={}, perf_results=[paced])
            with Path(paths["csv"]).open() as stream:
                result, = csv.DictReader(stream)
            self.assertEqual(float(result["host_step_mean_ms"]), 12.5)
            self.assertEqual(float(result["device_wall_median_ms"]), 8)
            self.assertEqual(result["device_gap"], "3.0")
            self.assertIn("paced_single", Path(paths["markdown"]).read_text())
            report = json.loads(Path(paths["json"]).read_text())
            self.assertEqual(report["performance"]["primary"][0]["gap_pause_ms"], 3)
