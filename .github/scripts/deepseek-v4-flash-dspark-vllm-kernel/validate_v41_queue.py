# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the vLLM 0.34 V1 queue on two CPU ranks with deferred graph copies."""

import unittest
from collections import deque
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import torch.distributed as dist
from vllm import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from v41_batch_replay import run_replay_window
from validate_v41_batch_replay import ReplayFixture


class QueueTests(ReplayFixture):
    def make_core(self):
        # Leave model loading and KV allocation out of this fixed-page CPU test.
        scheduler = object.__new__(AsyncScheduler)
        scheduler.running = []
        scheduler.set_pause_state(PauseState.UNPAUSED)
        scheduler.waiting = scheduler.kv_holding_waiting = scheduler.async_kv_waiting = ()
        scheduler.connector = scheduler.ec_connector = None
        scheduler.finished_req_ids = set()
        scheduler.num_waiting_for_streaming_input = 0
        scheduler.defer_block_free = False
        scheduler.num_sampled_tokens_per_step = scheduler.decode_stagger = 1
        scheduler.max_model_len = 512
        scheduler.current_step = 0
        scheduler._inflight_prefills = set()
        for rid in self.ids:
            req = Request(rid, [3], SamplingParams(max_tokens=128, ignore_eos=True), None)
            req.append_output_token_ids(7)
            req.num_computed_tokens = 1
            scheduler.running.append(req)
        scheduler.requests = {req.request_id: req for req in scheduler.running}
        self.schedules = []
        self.received = []

        def schedule(_throttle):
            batch = deepcopy(self.batch)
            batch.pending_structured_output_tokens = False
            batch.num_spec_tokens_to_schedule = self.width - 1
            batch.scheduled_cached_reqs.num_output_tokens = [
                r.num_output_tokens + r.num_output_placeholders for r in scheduler.running
            ]
            self.schedules.append(batch)
            scheduler.current_step += 1
            scheduler._update_after_schedule(batch)
            return batch

        def update(batch, output):
            self.assertIsInstance(output, ModelRunnerOutput)
            self.assertIs(batch, self.schedules[len(self.received)])
            self.assertEqual(output.req_ids, self.ids)
            self.received.append(output.sampled_token_ids)
            for req, tokens in zip(scheduler.running, output.sampled_token_ids, strict=True):
                rejected = self.width - len(tokens)
                req.num_computed_tokens -= rejected
                req.num_output_placeholders -= rejected
                req.num_in_flight_tokens -= self.width
                _, stopped = scheduler._update_request_with_output(req, tokens)
                self.assertFalse(stopped)
            return output.sampled_token_ids

        scheduler.schedule = schedule
        scheduler.update_from_output = update
        executor = object.__new__(UniProcExecutor)
        executor.driver_worker = self.original = Mock()
        core = SimpleNamespace(
            model_executor=executor,
            scheduler=scheduler,
            batch_queue=deque(maxlen=2),
            batch_queue_size=2,
            is_pooling_model=False,
            is_mm_encoder_only=False,
            async_scheduling=True,
            check_for_draft_tokens=False,
            log_error_detail=nullcontext,
            capture_iteration_details=nullcontext,
            _should_throttle_prefills=lambda: False,
            _process_aborts_queue=lambda: None,
            _attach_iteration_details=lambda *_: None,
            _attach_weight_version=lambda *_: None,
        )
        for method in ("step_with_batch_queue", "post_step", "_wait_for_output"):
            setattr(core, method, getattr(EngineCore, method).__get__(core))
        return core

    def check_window(self, size, width, bound, steps, expected):
        self.set_batch(size, width)
        core = self.make_core()
        window = self.open(stop_before=bound, group=dist.group.WORLD)
        delivered = []

        def tail(engine):
            self.assertIs(engine.model_executor.driver_worker, self.original)
            self.assertEqual(engine.scheduler.pause_state, PauseState.UNPAUSED)
            self.assertFalse(engine.batch_queue)
            self.assertTrue(window.closed)
            self.assertEqual(window.issued, window.retired)
            self.assertTrue(all(r.num_output_placeholders == 0 for r in engine.scheduler.running))
            return "tail"

        result = run_replay_window(core, window, max_steps=steps, deliver=delivered.append, handoff=tail)
        self.assertEqual(result, "tail")
        self.assertEqual(len(self.schedules), expected)
        self.assertEqual(window.issued, expected)
        self.assertEqual(delivered, self.received)
        self.assertEqual(len(delivered), expected)
        for step, rows in enumerate(delivered):
            for row, tokens in enumerate(rows):
                first = 100 * step + 10 * row
                self.assertEqual(tokens, list(range(first, first + 1 + (step + row) % width)))
        if expected > 1:
            self.assertEqual(self.stream.trace[:4], ["replay", "record", "replay", "record"])

    def test_four_token_boundary(self):
        self.check_window(8, 4, 9, 5, 1)

    def test_six_token_boundary(self):
        self.check_window(5, 6, 13, 5, 1)

    def test_shorter_peer_window(self):
        self.check_window(5, 6, 13 if dist.get_rank() else 128, 5, 1)

    def test_normal_drain(self):
        self.check_window(5, 6, 128, 5, 5)

    def test_four_token_drain(self):
        self.check_window(8, 4, 128, 5, 5)

    def test_no_room_for_first_step(self):
        self.check_window(8, 4, 5, 5, 0)

    def test_failed_delivery_blocks_tail_on_both_ranks(self):
        core = self.make_core()
        window = self.open(stop_before=13, group=dist.group.WORLD)
        handoff = Mock()

        def deliver(_rows):
            if dist.get_rank():
                raise RuntimeError("delivery failed")

        with self.assertRaisesRegex(RuntimeError, "delivery failed|Peer rejected"):
            run_replay_window(core, window, max_steps=5, deliver=deliver, handoff=handoff)
        handoff.assert_not_called()
        self.assertTrue(window.closed and window.failed)
        self.assertEqual(len(self.received), 1)
        self.assertIs(core.model_executor.driver_worker, self.original)

    def test_abort_on_peer_rejection(self):
        core = self.make_core()
        window = self.open(group=dist.group.WORLD)
        if dist.get_rank():
            self.batch.preempted_req_ids.add(self.ids[0])
        handoff = Mock()
        with self.assertRaises((RuntimeError, ValueError)):
            run_replay_window(core, window, max_steps=2, deliver=Mock(), handoff=handoff)
        handoff.assert_not_called()
        self.graph.replay.assert_not_called()
        self.assertIs(core.model_executor.driver_worker, self.original)
        self.assertTrue(window.closed and window.failed)


if __name__ == "__main__":
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        if dist.get_world_size() != 2:
            raise RuntimeError("Run with two CPU processes")
        unittest.main()
    finally:
        dist.destroy_process_group()
