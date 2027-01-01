# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression checks for asynchronous EP8 accuracy replay without device access."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from scripts.v41_dspark_eval import eval as driver
from scripts.v41_dspark_eval.runtime import (
    FIRST_HIDDEN, HOST_STEP_OUTPUT_NAMES, STATE_FEEDBACK, StandaloneDSparkSession, _host_replay_slots,
)


def _inputs():
    return {name: torch.full((8,), 4, dtype=torch.int32) for name in driver._STEP_INPUTS}


class AccuracyReplayTest(unittest.TestCase):
    def test_only_static_positive_spmd_inputs(self):
        steps = [{"inputs": _inputs()} for _ in range(3)]
        self.assertTrue(driver._static_accuracy_inputs(steps))
        for key in driver._STEP_INPUTS:
            steps[-1]["inputs"][key][-1] += 1
            self.assertFalse(driver._static_accuracy_inputs(steps))
            steps[-1]["inputs"][key][-1] -= 1
        for key in ("moe_num_tokens", "attention_num_tokens"):
            steps = [{"inputs": _inputs()} for _ in range(3)]
            for step in steps:
                step["inputs"][key][-1] = 0
            self.assertFalse(driver._static_accuracy_inputs(steps))
            for step in steps:
                step["inputs"][key].zero_()
            self.assertFalse(driver._static_accuracy_inputs(steps))

    def test_distinct_state_and_feedback_at_every_step(self):
        session = SimpleNamespace(host_buffers=_inputs())
        session.host_buffers.update({
            name: torch.zeros(8, 6 if name.startswith("post_mtp") else 2, 4, dtype=torch.int32)
            for name in HOST_STEP_OUTPUT_NAMES
        })
        session.host_slots = _host_replay_slots(session.host_buffers, True)
        outstanding = set()
        retired = []

        def submit(slot, *, capture_first):
            step = len(retired) + len(outstanding)
            self.assertEqual(slot, step % 2)
            self.assertEqual(capture_first, step == 0)
            self.assertNotIn(slot, outstanding)
            outstanding.add(slot)

            def result():
                self.assertEqual(len(outstanding), 1 if step in (0, 39) else 2)
                self.assertEqual(len(retired), step)
                for name in HOST_STEP_OUTPUT_NAMES:
                    session.host_slots[slot][name].fill_(step)
                outstanding.remove(slot)
                retired.append(step)

            return SimpleNamespace(result=result)

        session.submit_step = submit
        history = driver._replay_accuracy(session, [{"inputs": _inputs()}] * 40, 1)
        self.assertEqual(retired, list(range(40)))
        for index, (out, state, _) in enumerate(history):
            self.assertEqual(set(state), set(STATE_FEEDBACK))
            self.assertEqual(set(out), set(driver._STEP_OUTPUTS))
            self.assertEqual(state["mtp_logprobs_pool"].shape, (8, 1, 3, 4))
            for record in (out, state):
                self.assertTrue(all(torch.all(value == index) for value in record.values()))
        live = {key: val.clone() for key, val in history[-1][1].items()}
        driver._check_final_feedback(history[-1][1], live)
        for key in STATE_FEEDBACK:
            live[key][0].zero_()
            with self.assertRaisesRegex(RuntimeError, "final resident state"):
                driver._check_final_feedback(history[-1][1], live)
            live[key].fill_(39)

    def test_first_hidden_outputs_survive_scratch_reuse(self):
        session = StandaloneDSparkSession.__new__(StandaloneDSparkSession)
        session.compiled, session.worker, session.run_config = object(), Mock(), object()
        session.host_buffers = _inputs()
        session.host_slots = _host_replay_slots(session.host_buffers, True)
        session.param_names = list(FIRST_HIDDEN)
        session.device_buffers = {name: object() for name in FIRST_HIDDEN}
        session._first_hidden = {name: object() for name in FIRST_HIDDEN}
        session._slot_args = tuple(session._assemble_bound_args(slot) for slot in session.host_slots)
        for step in range(4):
            session.submit_step(step % 2, capture_first=not step)
            expected = session.device_buffers if step else session._first_hidden
            self.assertEqual(session.worker.submit.call_args.args[1:], tuple(expected.values()))
        with self.assertRaises(ValueError):
            session.submit_step(1, capture_first=True)
