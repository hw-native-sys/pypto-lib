# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise process log collection without initializing any device."""

from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from host_report import _capture, export_trace
from scripts.v41_dspark_eval.host_log import throughput_log, timing_log


@contextmanager
def stderr(path):
    path.write_text("worker start\n")
    yield


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runtime = SimpleNamespace()
        self.mods = patch.dict(sys.modules, {
            "pypto.runtime.bench": SimpleNamespace(_capture_fd_stderr=stderr),
            "simpler": SimpleNamespace(task_interface=self.runtime),
        })
        self.mods.start()
        self.addCleanup(self.mods.stop)

    def test_first_binding_wins_and_each_case_is_private(self):
        self.runtime._native_set_host_log_directory = lambda name: name
        self.runtime._flush_host_log = lambda timeout: True
        first = None
        for i in range(2):
            with throughput_log(self.root / "tasks", 8) as path:
                with timing_log(path):
                    (path.parent / "host/host.1.log").write_text("submit\n")
                    (path.parent / "host/host.2.log").write_text(f"worker {i}\n")
                self.assertEqual(path.read_text(), f"worker start\n\nsubmit\n\nworker {i}\n")
                if not first:
                    first = path
        pattern = "tasks/traces-*/b8.strace.log"
        with self.assertRaises(ValueError):
            _capture(self.root, pattern, {})
        digest = hashlib.sha256(first.read_bytes()).hexdigest()
        self.assertEqual(_capture(self.root, pattern, {"trace_sha256": digest}), first)
        first.write_text("changed")
        with self.assertRaises(ValueError):
            _capture(self.root, pattern, {"trace_sha256": digest})

    def test_exporter_warnings_invalidate_measurements(self):
        log, dest = self.root / "raw.log", self.root / "trace.json"
        for warning in ("pid 20 dropped 1 host-log record(s)", "1 of 35 [STRACE] records are incomplete"):
            def partial(cmd, **options):
                Path(cmd[-1]).write_text("{}")
                options["stdout"].write("warning: " + warning)

            with patch("host_report.subprocess.run", side_effect=partial):
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    export_trace(self.root / "env.sh", log, dest)
                self.assertFalse(dest.exists())

    def test_reject_child_flush_warning(self):
        (self.root / "strace.log").write_text("WARNING: host-log flush timed out after 1000 ms")
        with self.assertRaisesRegex(ValueError, "Host log flush"):
            _capture(self.root, "strace.log", {})

    def test_stderr_and_incomplete_spool(self):
        path = self.root / "strace.log"
        with timing_log(path):
            pass
        self.assertEqual(path.read_text(), "worker start\n")
        self.runtime._native_set_host_log_directory = lambda name: name
        self.runtime._flush_host_log = lambda timeout: False
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            with timing_log(path):
                pass


if __name__ == "__main__":
    unittest.main()
