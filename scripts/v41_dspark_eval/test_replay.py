# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the feedback window, device state ownership and error paths."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.v41_dspark_eval import replay
from scripts.v41_dspark_eval.replay import ReplayGap, parse_device_gap, replay_gap, replay_steps


class ReplayTests(unittest.TestCase):
    def test_two_pending_handles_with_isolated_boundaries(self):
        for n in (1, 2, 3, 4, 7, 8):
            with self.subTest(steps=n):
                pending = []
                unread = {}
                seen = []

                def submit(i, slot):
                    self.assertEqual(pending, [] if i < 2 else [i - 1])
                    self.assertEqual(i % 2, slot)
                    self.assertNotIn(slot, unread)
                    pending.append(i)

                    def result():
                        self.assertEqual(pending.pop(0), i)
                        unread[slot] = i

                    return SimpleNamespace(result=result)

                def consume(i, slot, elapsed_ms):
                    self.assertEqual(unread.pop(slot), i)
                    self.assertEqual(pending, [] if i in (0, n - 1) else [i + 1])
                    seen.append(i)

                replay_steps(n, submit, consume)
                self.assertEqual(seen, list(range(n)))
                self.assertFalse(pending or unread)

    def test_bad_result_drains_successor_and_stops_submission(self):
        calls = []
        done = []

        def submit(i, slot):
            calls.append(i)

            def result():
                done.append(i)
                if i == 1:
                    raise RuntimeError("device failure")

            return SimpleNamespace(result=result)

        with self.assertRaisesRegex(RuntimeError, "device failure"):
            replay_steps(5, submit, lambda *args: None)
        self.assertEqual(calls, [0, 1, 2])
        self.assertEqual(done, calls)

    def test_rejected_submit_drains_older_handle(self):
        done = []

        def submit(i, slot):
            if i == 3:
                raise RuntimeError("submit rejected")
            return SimpleNamespace(result=lambda: done.append(i))

        with self.assertRaisesRegex(RuntimeError, "submit rejected"):
            replay_steps(5, submit, lambda *args: None)
        self.assertEqual(done, [0, 1, 2])

    def test_check_failure_drains_successor(self):
        done = []

        def submit(i, slot):
            def result():
                done.append(i)
                if i == 2:
                    raise RuntimeError("failure while draining")
            return SimpleNamespace(result=result)

        def consume(i, slot, elapsed):
            if i == 1:
                raise ValueError("bad output")

        with self.assertRaisesRegex(ValueError, "bad output") as exc:
            replay_steps(6, submit, consume)
        self.assertEqual(done, [0, 1, 2])
        self.assertIsInstance(exc.exception.__cause__, RuntimeError)

    def test_gap_options(self):
        for invalid in (-1, "inf", "nan", "once", 1e400, None, True, [4]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_device_gap(invalid)
        for disabled in ("off", 0, "0.00"):
            self.assertEqual(parse_device_gap(disabled), "off")
        self.assertEqual(parse_device_gap("1.50"), parse_device_gap(1.5))
        self.assertEqual(replay_gap("off", 256), ReplayGap())
        self.assertEqual(replay_gap("1.5", 8), ReplayGap(1, 1.5))

    def test_auto_uses_the_per_card_batch(self):
        for batch, expected in (
            (8, ReplayGap()), (16, ReplayGap()), (32, ReplayGap()),
            (64, ReplayGap(3, 6.0)), (128, ReplayGap(1, 7.0)), (256, ReplayGap(1, 23.0)),
        ):
            with self.subTest(batch=batch):
                self.assertEqual(replay_gap("auto", batch), expected)
                self.assertEqual(replay_gap("off", batch), ReplayGap())

    def test_drain_before_wait_and_charge_elapsed_time_once(self):
        for width in (1, 2, 3):
            with self.subTest(width=width):
                clock = 0
                pending, waits, measured = [], [], []

                def delay(seconds):
                    nonlocal clock
                    self.assertFalse(pending)
                    waits.append((len(measured), round(seconds * 1000)))
                    clock += round(seconds * 1e9)

                def submit(i, slot):
                    self.assertEqual(slot, i % 2)
                    pending.append(i)
                    self.assertLessEqual(len(pending), min(2, width))

                    def result():
                        nonlocal clock
                        self.assertEqual(pending.pop(0), i)
                        clock += 1_000_000

                    return SimpleNamespace(result=result)

                def consume(i, slot, elapsed):
                    nonlocal clock
                    measured.append(elapsed)
                    clock += 7_000_000 if i == 0 else 2_000_000

                with patch.object(replay, "monotonic_ns", lambda: clock), patch.object(replay, "sleep", delay):
                    stamps = replay_steps(13, submit, consume, gap=ReplayGap(width, 5))
                boundaries = list(range(1 + width, 13, width))
                self.assertEqual(waits, [(j, 3) for j in boundaries])
                self.assertEqual(measured, [1, 8] + [6 if j in boundaries else 3 for j in range(2, 13)])
                self.assertEqual(sum(measured), stamps[-1] / 1e6)
                self.assertFalse(pending)

    def test_failure_stops_a_paced_burst(self):
        submitted, drained = [], []

        def submit(i, slot):
            submitted.append(i)
            return SimpleNamespace(result=lambda: drained.append(i))

        def consume(i, slot, elapsed):
            if i == 1:
                raise ValueError("invalid feedback")

        with self.assertRaisesRegex(ValueError, "invalid feedback"):
            replay_steps(8, submit, consume, gap=ReplayGap(2))
        self.assertEqual(submitted, [0, 1, 2])
        self.assertEqual(drained, submitted)
