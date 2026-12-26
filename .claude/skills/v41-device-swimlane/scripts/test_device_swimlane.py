# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run with unittest discover from the driver root in a prepared decode environment."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import capture
import render
from scripts.v41_dspark_eval import eval as throughput, runtime
from scripts.v41_lowlat_eval import eval as lowlat


class CaptureTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_benchmark_stays_unprofiled(self):
        parser = throughput.build_parser()
        self.assertTrue(all(case.enable_chip_swimlane == 0
                            for case in throughput._perf_cases(parser.parse_args(["perf"]), {})))
        for flags in (["--batches", "8,16"], ["--batches", "8", "--resume"],
                      ["--batches", "8", "--enable-chip-swimlane", "1"]):
            with self.assertRaises(ValueError):
                capture.selection("throughput", throughput, ["perf", *flags])
        self.assertEqual(lowlat.program.run_config(range(8)).enable_chip_swimlane, 0)

    def test_diagnostic_dispatch(self):
        # Exercise PyPTO's real config builder and native Simpler properties without NPU initialization.
        from pypto.runtime import distributed_runner

        class Worker:
            _prepare_dispatch_config = distributed_runner.DistributedWorker._prepare_dispatch_config

        worker = Worker()
        config = lowlat.program.run_config(range(8))
        compiled = SimpleNamespace(output_dir=self.root, _distributed_config=config.distributed_config)
        raw = self.root / "raw"
        with (patch.object(distributed_runner, "_run_directory", return_value=self.root),
              patch.object(runtime, "prepare_persistent", return_value=nullcontext(worker)) as prepare):
            with capture.capture_step(runtime, raw, 2):
                with runtime.prepare_persistent(compiled, config) as session:
                    for index in range(3):
                        call, directory, twice = session._prepare_dispatch_config(compiled, config, index + 1)
                        self.assertIsNone(directory)
                        self.assertFalse(twice)
                        self.assertEqual(call.enable_chip_swimlane, int(index == 2))
                        self.assertEqual(call.enable_dep_gen, index == 2)
                        self.assertEqual(call.output_prefix, str(raw) if index == 2 else "")
            self.assertIs(runtime.prepare_persistent, prepare)
            self.assertFalse(config.dfx_options().any())
            self.assertFalse(worker._prepare_dispatch_config(compiled, config, 4)[0].enable_chip_swimlane)

    def test_failure_restores_hooks(self):
        original = runtime.prepare_persistent
        with self.assertRaisesRegex(RuntimeError, "decode steps"):
            with capture.capture_step(runtime, self.root / "raw", 0):
                pass
        self.assertIs(runtime.prepare_persistent, original)

    def test_selection(self):
        (self.root / "plan.json").write_text(json.dumps({"warmup": 10, "rounds": 100}))
        options = ["perf", "--cases", "1", "--workdir", str(self.root)]
        self.assertEqual(capture.selection("lowlat", lowlat, options), 10)
        with self.assertRaises(ValueError):
            capture.selection("lowlat", lowlat, [*options, "--check-replay"])
        with patch.dict(os.environ, TASK_DEVICE="0,1,2,3,4,5,6,6", PYPTO_BENCH="1"):
            with self.assertRaisesRegex(ValueError, "eight distinct"):
                capture.capture("lowlat", self.root, [])
            self.assertEqual(os.environ["PYPTO_BENCH"], "1")


class RenderTest(unittest.TestCase):
    def test_invalid_captures(self):
        info = dict(processing_complete=True, metadata_complete=True,
                    execution_end=dict(status=0, dropped_records=0))
        task = dict(core_type="aic", core_id=0, start_time_us=2, end_time_us=4)
        data = dict(chip_swimlane_level=1, timeline_metadata=dict(collection=info), tasks=[task])
        with patch("simpler_setup.tools.swimlane_converter.read_perf_data", return_value=data):
            self.assertEqual(render.read_rank("records", 0), {("aic", 0): [(2, 4)]})
            for changes in (dict(processing_complete=False), dict(dispatch=dict(chip_rank=1)),
                            dict(execution_end=dict(status=0, dropped_records=1))):
                with patch.dict(info, changes), self.assertRaises(ValueError):
                    render.read_rank("records", 0)
            for tasks in ([], [{**task, "end_time_us": float("nan")}]):
                with patch.dict(data, tasks=tasks), self.assertRaises(ValueError):
                    render.read_rank("records", 0)

    def test_rank_selection_and_missing_records(self):
        def lanes(path, rank):
            return {("aic", 0): [(100, 102)], ("aiv", 32): [(101, 103 + abs(4 - rank))]}

        def convert(cmd, **kwargs):
            task = {"ph": "X", "dur": 2, "args": {"taskId": 1}}
            Path(cmd[cmd.index("-o") + 1]).write_text(json.dumps({"traceEvents": [task]}))

        with (TemporaryDirectory() as folder, patch.object(render, "read_rank", lanes),
              patch.object(render.subprocess, "run", convert)):
            output = Path(folder)
            for rank in range(8):
                raw = output / "raw" / f"rank{rank}" / "d0" / "recording_0" / "execution_1"
                raw.mkdir(parents=True)
                if rank == 7:
                    with self.assertRaisesRegex(ValueError, "rank7"):
                        render.render(output, "A & B", range(8), output / "raw")
                    self.assertFalse((output / "report.md").exists())
                (raw / render.RECORD).touch()
            render.render(output, "A & B", range(8), output / "raw", result="test.json")
            report = (output / "report.md").read_text()
            self.assertIn("![Device swimlane](rank4.svg)", report)
            self.assertEqual(report.count("[Records]"), 8)
            self.assertEqual(len(list(output.glob("*.svg"))), 8)
            text = "".join(ET.parse(output / "rank4.svg").getroot().itertext())
            self.assertIn("0.003 ms", text)
            self.assertIn("AIC 0", text)
            self.assertIn("AIV 32", text)
