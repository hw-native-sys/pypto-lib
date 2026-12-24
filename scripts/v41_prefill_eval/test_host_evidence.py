# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU tests for Prefill-only trace export and the two upstream Engram layouts."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from attachments import terminal
from common import init_engram
from host_evidence import public_trace, verify_trace


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.ids = list(reversed(range(8)))
        entries = []
        events = [dict(pid=37001, ph="M", name="process_name", args=dict(name="L3 Worker / PID 37001"))]
        self.clocks = {}
        for rank, device in enumerate(self.ids):
            pid = 51000 + rank
            instances = []
            for step in range(6):
                start = 10000 * (step + 1)
                self.clocks[pid, step] = dict(aicore=1000 + rank, dev=2000, device=device,
                                               start=start, end=start + 2000, hz=10**9)
                instances.append(dict(run_id=step, host_invocation=step, os_pid=pid, device_id=device,
                                      start_cycle=start, end_cycle=start + 2000, counter_frequency_hz=10**9,
                                      device_wall_ns=2000))
                events.append(dict(pid=pid, tid=pid, name="Chip Execution", ph="X", ts=start / 1000,
                                   cat="host_device_execution", cname="good", dur=2, id=f"host_block_{len(events)}",
                                   args=dict(source_event_name="chip.run.runner_run.device_wall",
                                             private_path="/tmp/private", os_pid=pid, start_cycle=start)))
            entries.append(dict(device_id=device, instances=instances))
        for phase, number in (("s", 1), ("f", 2)):
            events.append(dict(pid=51000, tid=51000, name="thread order", ph=phase, ts=number * 10,
                               cat="host_flow", id=100, bind_id=f"host_block_{number}", args={}))
        self.trace = dict(displayTimeUnit="ns", traceEvents=events,
                          metadata=dict(runtime="host_build_graph", host_flows=dict(edges=[1], omitted_edges=[]),
                                        chip_execution=dict(devices=entries)))

    def test_warmup_stays_in_trace_only(self):
        measurements = verify_trace(self.trace, self.ids, 6, self.clocks.copy())
        self.assertEqual(len(measurements), 40)
        self.assertEqual(measurements[0], dict(step=1, rank=0, device_ms=.002, aicore_ms=.001))
        public = public_trace(self.trace, self.ids)
        for value in ("private_path", "51000", "37001", "start_cycle"):
            self.assertNotIn(value, public)
        events = json.loads(public)["traceEvents"]
        self.assertEqual(len(events), len(self.trace["traceEvents"]))
        for original, event in zip(self.trace["traceEvents"], events, strict=True):
            for key in ("ts", "dur", "bind_id", "id", "ph"):
                self.assertEqual(original.get(key), event.get(key))
        self.trace["traceEvents"].pop()
        with self.assertRaisesRegex(ValueError, "Unpaired flow"):
            public_trace(self.trace, self.ids)

    def test_incomplete_trace_is_rejected(self):
        self.clocks[51000, 5]["dev"] += 1
        with self.assertRaisesRegex(ValueError, "disagrees"):
            verify_trace(self.trace, self.ids, 6, self.clocks.copy())
        self.trace["metadata"]["host_flows"]["omitted_edges"] = [1]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify_trace(self.trace, self.ids, 6, self.clocks.copy())

    def test_release_only_known_terminal_lines(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "task.log"
            log = ("[REPEAT] begin step 1\n[RUN] data in /tmp/private\n[STRACE] pid=100\n"
                   "[REPEAT] end step 1\n[FWD] Aligned output sanity checks passed.\n")
            path.write_text(log)
            self.assertNotIn("private", terminal(path.parent, 1))
            self.assertNotIn("pid", terminal(path.parent, 1))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                terminal(path.parent, 6)


class EngramTests(unittest.TestCase):
    def test_each_logical_field_reaches_both_layers_on_every_rank(self):
        class Runtime:
            def create_buffer(self, size):
                return SimpleNamespace(shm=SimpleNamespace(buf=memoryview(bytearray(size))))

            def release_buffer(self, buf):
                buf.shm.buf.release()

            def copy_to(self, dev, buf, dst_offset, nbytes):
                dev[dst_offset:dst_offset + nbytes] = buf.shm.buf[:nbytes]

            def copy_from(self, buf, dev, src_offset, nbytes):
                buf.shm.buf[:nbytes] = dev[src_offset:src_offset + nbytes]

        for packed in (False, True):
            fields = {"engram_payload": 264} if packed else {"engram_payload": 256, "engram_scales": 8}
            specs = [SimpleNamespace(name=nm, shape=[32, width], dtype=SimpleNamespace(get_byte=lambda: 1))
                     for nm, width in fields.items()]
            devices = [{nm: memoryview(bytearray(32 * width)) for nm, width in fields.items()} for _ in range(8)]
            native = SimpleNamespace(local_context=lambda r: SimpleNamespace(buffers=devices[r]),
                                     buffer_range=lambda nm: (0, fields[nm] * 32))
            domain = SimpleNamespace(buffers=specs, members=range(8), _native=native, _memory_source="device")
            with self.subTest(packed=packed), patch.object(init_engram, "_SHARD_ROWS", 16):
                records = init_engram.fill_domain(SimpleNamespace(_w=Runtime()), domain, chunk_bytes=2112)
                self.assertEqual([r["bytes_per_rank"] for r in records], [8192, 256])
                for dev in devices:
                    self.assertEqual(bytes(dev["engram_payload"]),
                                     (bytes([32]) * 256 + (bytes([127]) * 8 if packed else b"")) * 32)
                    if not packed:
                        self.assertEqual(bytes(dev["engram_scales"]), bytes([127]) * 256)
