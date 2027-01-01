# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU tests for low-latency trace alignment and single-request timing."""

from contextlib import nullcontext
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from scripts.v41_lowlat_eval.metrics import attach_samples, capture_trace, parse_trace, summarize


def _dispatch(us):
    return SimpleNamespace(spans=[
        SimpleNamespace(name="chip.run.runner_run.aicore_wall", dur_us=us),
        SimpleNamespace(name="chip.run.runner_run.device_wall", dur_us=us + 100),
    ])


class TraceTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "trace.log"
        self.stats = SimpleNamespace(
            warmup=3, fallback_flattened=False, unstable_dispatch_slots=False,
            rounds_dispatches=[{40: [_dispatch(1000)], 41: [_dispatch(2000)]}],
        )
        self.parser = Mock(return_value=self.stats)
        self.log = Mock()
        bench = SimpleNamespace(_parse_stats_from_strace=self.parser, _STRACE_LOG_LEVEL="timing",
                                _capture_fd_stderr=lambda path: nullcontext())
        runtime = SimpleNamespace(configure_log=self.log, current_level=lambda: 40)
        modules = patch.dict(sys.modules, {"pypto.runtime.bench": bench, "pypto.runtime.log_config": runtime})
        modules.start()
        self.addCleanup(modules.stop)
        self.path.write_text("[chip_process pid=40 dev=7]\n[chip_process pid=41 dev=3]\n", encoding="utf-8")

    def test_capture_restores_settings_on_error(self):
        with patch.dict(os.environ, SIMPLER_DEVICE_STRACE_ENABLE="0"):
            with self.assertRaisesRegex(RuntimeError, "dispatch"):
                with capture_trace(self.path):
                    self.assertEqual(os.environ["SIMPLER_DEVICE_STRACE_ENABLE"], "1")
                    raise RuntimeError("dispatch")
            self.assertEqual(os.environ["SIMPLER_DEVICE_STRACE_ENABLE"], "0")
            self.assertEqual(self.log.call_args_list, [call("timing"), call(40)])

    def test_device_order_and_warmup(self):
        for tp in (2, 4, 8):
            devices = tuple(reversed(range(tp)))
            text = "".join(f"[chip_process pid={40 + dev} dev={dev}]" for dev in range(tp))
            self.path.write_text(text, encoding="utf-8")
            self.stats.rounds_dispatches = [
                {40 + dev: [_dispatch(1000 + 10 * step + dev)] for dev in range(tp)} for step in range(2)
            ]
            raw = parse_trace(self.path, devices, 3, 2)
            self.parser.assert_called_with(text, warmup=3, rounds=2, distributed=True)
            self.assertEqual(raw["aicore_wall_us"][0], [1000 + dev for dev in devices])
            self.assertEqual(raw["device_wall_us"][1], [1110 + dev for dev in devices])

    def test_invalid_worker_mapping(self):
        for devices in ((7, 7), (7, 2), (7, 3, 2, 1)):
            with self.assertRaises(ValueError):
                parse_trace(self.path, devices, 3, 1)
        with self.path.open("a", encoding="utf-8") as log:
            log.write("[chip_process pid=41 dev=7]")
        with self.assertRaisesRegex(ValueError, "two device IDs"):
            parse_trace(self.path, (7, 3), 3, 1)

    def test_incomplete_or_duplicate_dispatch(self):
        for field in ("fallback_flattened", "unstable_dispatch_slots"):
            with patch.object(self.stats, field, True), self.assertRaises(ValueError):
                parse_trace(self.path, (7, 3), 3, 1)
        for dispatches in ([], [_dispatch(100), _dispatch(200)]):
            self.stats.rounds_dispatches[0][41] = dispatches
            with self.assertRaisesRegex(ValueError, "one decode"):
                parse_trace(self.path, (7, 3), 3, 1)

    def test_missing_duplicate_or_zero_span(self):
        for spans in ([], _dispatch(0).spans, _dispatch(1).spans[:1], _dispatch(2).spans * 2):
            self.stats.rounds_dispatches[0][41][0].spans = spans
            with self.assertRaisesRegex(ValueError, "span"):
                parse_trace(self.path, (7, 3), 3, 1)


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.samples = {
            "aicore_wall_us": [[5000, 1000], [1200, 2000], [1300, 3000]],
            "device_wall_us": [[6000, 1500], [2100, 3000], [2150, 4000]],
        }

    def test_step_maxima_and_accepted_tokens(self):
        result = summarize(self.samples, [1, 6, 3])
        self.assertEqual(result["accepted_tokens"], 10)
        self.assertAlmostEqual(result["mean_accepted"], 10 / 3)
        timing = result["aicore_wall_us"]
        self.assertEqual(timing["p50_ms"], 3)
        self.assertAlmostEqual(timing["p90_ms"], 4.6)
        self.assertAlmostEqual(timing["p99_ms"], 4.96)
        self.assertEqual(timing["fastest_rank"], 0)
        self.assertEqual(timing["fastest_rank_median_ms"], 1.3)
        self.assertEqual(timing["per_rank_median_ms"], [1.3, 2])
        self.assertEqual(timing["tpot_ms"], 1)
        self.assertEqual(timing["tokens_per_second"], 1000)
        self.assertEqual(result["device_wall_us"]["tpot_ms"], 1.3)

    def test_each_context_drops_its_own_warmup(self):
        records = [dict(warmup=1, rounds=2), dict(warmup=2, rounds=1)]
        samples = {key: [[n, n + 100] for n in range(6)] for key in self.samples}
        attach_samples(records, samples)
        self.assertEqual(records[0]["samples"]["device_wall_us"], [[1, 101], [2, 102]])
        self.assertEqual(records[1]["samples"]["aicore_wall_us"], [[5, 105]])
        samples["aicore_wall_us"].pop()
        with self.assertRaisesRegex(ValueError, "Trace length"):
            attach_samples(records, samples)

    def test_single_round(self):
        result = summarize({name: rows[:1] for name, rows in self.samples.items()}, [3])
        self.assertEqual(result["device_wall_us"]["p99_ms"], 6)

    def test_invalid_replay(self):
        for counts in ([], [1, 2], [0, 1, 1], [True, 2, 3], [1, 7, 1]):
            with self.assertRaises(ValueError):
                summarize(self.samples, counts)
        for row in ([1, 2, 3, 4], [0, 1], [-1, 2], [float("inf"), 1], [2, float("nan")]):
            self.samples["device_wall_us"][0] = row
            with self.assertRaises(ValueError):
                summarize(self.samples, [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
