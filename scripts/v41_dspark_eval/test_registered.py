# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check closure registration without starting an accelerator runtime."""

import unittest

from scripts.v41_runtime import _registered


class TestRegistrations(unittest.TestCase):
    def test_retire_after_wait(self):
        class Run:
            def wait(self, *, timed_out=False):
                if timed_out:
                    raise TimeoutError

        live = []

        class CallableHandle:
            pass

        class Worker:
            level = 3

            def submit(self, callable: CallableHandle, *args):
                return Run() if callable in live else callable

            def register(self, fn, *, kind):
                token = (object(), kind)
                live.append(token)
                return token

            def unregister(self, token):
                live.remove(token)

        def orch_fn():
            pass

        orig = Worker.submit
        w = Worker()
        with _registered(Worker, Run):
            self.assertIs(w.submit(orch_fn), orch_fn)
            orch_fn.__module__ = "pypto.runtime.distributed_runner"
            one, two = w.submit(orch_fn), w.submit(orch_fn)
            self.assertEqual([kind for _, kind in live], ["orch", "orch"])
            with self.assertRaises(TimeoutError):
                one.wait(timed_out=True)
            self.assertEqual(len(live), 2)
            one.wait()
            one.wait()
            self.assertEqual(len(live), 1)
            two.wait()
            self.assertFalse(live)
        self.assertIs(Worker.submit, orig)

    def test_legacy_api_is_unchanged(self):
        class CallableHandle:
            pass

        class Worker:
            def submit(self, callable):
                return callable

        class Run:
            def wait(self):
                pass

        orig = Worker.submit
        with _registered(Worker, Run):
            self.assertIs(Worker.submit, orig)
