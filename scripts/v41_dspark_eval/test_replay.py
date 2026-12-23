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

from scripts.v41_dspark_eval.replay import replay_steps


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
