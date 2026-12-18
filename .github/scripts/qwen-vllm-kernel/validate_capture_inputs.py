# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for capture staging, sampling permits and stream ownership."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch
from capture_inputs import CaptureInputs, EagerInputs, permits_borrowed_logits
from capture_overlap import IdentityProof, StageRing, replay_barrier_required


class _Completion:
    def __init__(self):
        self.complete = True
        self.records = []

    def query(self):
        return self.complete

    def record(self, stream):
        self.complete = False
        self.records.append(stream)

    def synchronize(self):
        self.complete = True


def _greedy_metadata():
    return SimpleNamespace(
        all_greedy=True,
        no_penalties=True,
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        max_num_logprobs=None,
        logitsprocs=SimpleNamespace(non_argmax_invariant=[]),
    )


class CaptureInputsValidation(TestCase):
    def test_sampling_completion_failure_invalidates_anchor(self):
        trace = []
        main_stream = SimpleNamespace(synchronize=lambda: trace.append("main"))
        prep = SimpleNamespace(synchronize=lambda: trace.append("prep"))
        copy = SimpleNamespace(synchronize=lambda: trace.append("copy"))
        runner = SimpleNamespace(device=0, async_output_copy_stream=copy)
        npu = SimpleNamespace(Event=_Completion, Stream=lambda device: prep)
        with patch.object(torch, "npu", npu, create=True):
            policy = EagerInputs(runner)
            policy.main = main_stream
            policy.ring.staged(policy.ring.acquire(1, 0), main_stream)
            policy.consumer_recorded = True
            with patch.object(policy.consumer_done, "record", side_effect=RuntimeError("record failed")):
                with self.assertRaisesRegex(RuntimeError, "record failed"):
                    policy.sampled(SimpleNamespace(async_copy_ready_event=object()))
            self.assertEqual(trace, ["prep", "main", "copy"])
            self.assertIsNone(policy.ring.anchor)
            self.assertFalse(policy.consumer_recorded)

    def test_eager_prepare_failure_drains_before_reuse(self):
        waits = []
        prep = SimpleNamespace(wait_event=waits.append, synchronize=lambda: waits.append("prep"))
        main = SimpleNamespace(synchronize=lambda: waits.append("main"))
        runner = SimpleNamespace(device=0, input_batch=SimpleNamespace(sampling_metadata=_greedy_metadata()))
        npu = SimpleNamespace(Event=_Completion, Stream=lambda device: prep, stream=nullcontext)
        with patch.object(torch, "npu", npu, create=True):
            policy = EagerInputs(runner, capacity=2)
            policy.main = main
            first = policy.ring.acquire(1, 0)
            policy.ring.staged(first, main)
            policy.slot = second = policy.ring.acquire(1, 0)

            def fail():
                raise RuntimeError("after enqueue")

            with self.assertRaisesRegex(RuntimeError, "after enqueue"):
                policy.prepare(fail)
            self.assertEqual(second.ready.records, [prep])
            self.assertFalse(policy.preparing)
            self.assertTrue(second.leased)
            policy.abort()
            self.assertEqual(waits, [first.done, "prep", "main"])
            self.assertTrue(second.ready.query())
            self.assertFalse(second.leased)
            self.assertIsNone(policy.ring.anchor)
            self.assertIsNone(policy.slot)

    def test_eager_staging_orders_metadata_without_graph_recording(self):
        trace = []

        class Stream:
            def __init__(self, stream_id):
                self.stream_id = stream_id

            def wait_event(self, event):
                trace.append((self.stream_id, event))

            def synchronize(self):
                trace.append((self.stream_id, "sync"))

        main, prep = Stream(1), Stream(2)
        npu = SimpleNamespace(Event=_Completion, Stream=lambda device: prep, current_stream=lambda _: main,
                              stream=lambda stream: nullcontext(stream))
        batch = SimpleNamespace(num_reqs=16, prev_sampled_token_ids=object(), sampling_metadata=_greedy_metadata())
        runner = SimpleNamespace(device=0, model=SimpleNamespace(kernel=None), input_batch=batch,
                                 pcp_size=1, dcp_size=1, use_async_spec_decode=False, speculative_config=None,
                                 uses_mrope=False, uses_xdrope_dim=0, use_compress=False, lora_config=None,
                                 num_accepted_tokens_event=None, with_prefill=False)
        step = SimpleNamespace(total_num_scheduled_tokens=16, scheduled_new_reqs=[], scheduled_spec_decode_tokens={},
                               num_scheduled_tokens=dict.fromkeys(range(16), 1), has_structured_output_requests=False)
        with patch.object(torch, "npu", npu, create=True):
            policy = EagerInputs(runner)
            self.assertFalse(policy.begin(step))
            runner.model.kernel = SimpleNamespace(closed=False)
            self.assertTrue(policy.begin(step))
            policy.prepare(lambda: None)
            policy.stage_complete()
            anchor = policy.slot.done
            policy.finish()
            self.assertFalse(trace)
            self.assertTrue(policy.begin(step))

            def prepare():
                with policy.input_ids_context() as stream:
                    trace.append((stream.stream_id, "ids"))
                return policy.produce_indices(torch.arange(1, 17), [1] * 16, range(17))

            indices = policy.prepare(prepare)
            self.assertEqual(trace, [(2, anchor), (1, "ids"), (1, policy.slot.ready)])
            self.assertEqual(policy.slot.ready.records, [prep])
            policy.stage_complete()
            output = torch.arange(32, dtype=torch.float32).view(16, 2)
            self.assertIs(policy.select(output, indices, output), output)
            indices[0] = 1
            self.assertTrue(torch.equal(policy.select(output, indices, output), output[indices]))
            policy.finish()
            main = Stream(3)
            self.assertTrue(policy.begin(step))
            self.assertIsNone(policy.ring.anchor)
            policy.native_complete()
            policy.finish()
            step.scheduled_new_reqs = [object()]
            self.assertFalse(policy.begin(step))
            policy.close()
            self.assertTrue(policy.ring.closed)
            self.assertEqual(trace[-2:], [(2, "sync"), (3, "sync")])

    def test_bounded_slots_and_backpressure(self):
        ring = StageRing(_Completion, capacity=2)
        first = ring.acquire(1, 0)
        ring.staged(first, "main")
        second = ring.acquire(1, 0)
        ring.staged(second, "main")
        self.assertIsNone(ring.acquire(1, 0))
        self.assertEqual(ring.slot_count, 2)
        first.done.complete = True
        recycled = ring.acquire(1, 0)
        self.assertIs(recycled, first)
        self.assertNotEqual(recycled.sequence, second.sequence)
        self.assertFalse(recycled.snapshots)

    def test_epoch_never_reuses_stale_anchor(self):
        for transition in ["prefill", "batch", "reset", "exception", "stream"]:
            with self.subTest(transition=transition):
                ring = StageRing(_Completion, capacity=2)
                lease = ring.acquire(1, 0)
                ring.staged(lease, "main")
                self.assertIs(ring.anchor, lease.done)
                ring.invalidate(transition)
                self.assertIsNone(ring.anchor)
                self.assertIsNot(ring.acquire(1, 0), lease)
                self.assertIs(lease.done.complete, False)
                ring.close()
                self.assertTrue(lease.done.complete)
                self.assertIsNone(ring.anchor)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    ring.acquire(1, 0)

    def test_generation_and_stream_changes_reset_anchor(self):
        ring = StageRing(_Completion, capacity=3)
        lease = ring.acquire(1, 0)
        ring.staged(lease, "main")
        ring.acquire(2, 0)
        self.assertIsNone(ring.anchor)
        lease = ring.acquire(2, 0)
        ring.staged(lease, "other")
        ring.acquire(2, 1)
        self.assertIsNone(ring.anchor)

    def test_identity_requires_producer_and_current_step(self):
        proof = IdentityProof()
        indices = SimpleNamespace(_version=0)
        self.assertFalse(proof.matches(indices, 16, 3))
        proof.produced(indices, [1] * 16, tuple(range(17)), 3)
        self.assertTrue(proof.matches(indices, 16, 3))
        self.assertFalse(proof.matches(object(), 16, 3))
        self.assertFalse(proof.matches(indices, 16, 4))
        proof.produced(indices, [1, 2], (0, 1, 3), 4)
        self.assertFalse(proof.matches(indices, 2, 4))

    def test_identity_rejects_even_equal_shape_nonidentity(self):
        proof = IdentityProof()
        indices = SimpleNamespace(_version=0)
        proof.produced(indices, [1] * 16, (0,) + tuple(range(2, 18)), 1)
        self.assertFalse(proof.matches(indices, 16, 1))

    def test_identity_rejects_mutated_indices(self):
        proof = IdentityProof()
        indices = SimpleNamespace(_version=0)
        proof.produced(indices, [1] * 16, range(17), 1)
        self.assertTrue(proof.matches(indices, 16, 1))
        indices._version += 1
        self.assertFalse(proof.matches(indices, 16, 1))

    def test_identity_without_mutation_counter_falls_back(self):
        proof = IdentityProof()
        indices = object()
        proof.produced(indices, [1] * 16, range(17), 1)
        self.assertFalse(proof.matches(indices, 16, 1))

    def test_pressure_recycles_bounded_resources(self):
        ring = StageRing(_Completion, capacity=4)
        for sequence in range(2000):
            slot = ring.acquire(sequence // 101, sequence // 67)
            self.assertIsNotNone(slot)
            ring.staged(slot, "main")
            if sequence % 13 == 0:
                ring.invalidate("prefill")
            slot.done.complete = True
        self.assertEqual(ring.slot_count, 4)
        ring.close()

    def test_sampling_fallback(self):
        for condition in ["greedy", "penalty", "mask", "bad_words", "logprobs", "processor", "namesake"]:
            with self.subTest(condition=condition):
                metadata = _greedy_metadata()
                self.assertTrue(permits_borrowed_logits(metadata))
                if condition == "greedy":
                    metadata.all_greedy = False
                elif condition == "penalty":
                    metadata.no_penalties = False
                elif condition == "mask":
                    metadata.allowed_token_ids_mask = torch.ones(2, dtype=torch.bool)
                elif condition == "bad_words":
                    metadata.bad_words_token_ids = {0: [[1]]}
                elif condition == "logprobs":
                    metadata.max_num_logprobs = 1
                elif condition == "namesake":
                    processor = type("LogitBiasLogitsProcessor", (), {"biases": {}})()
                    metadata.logitsprocs.non_argmax_invariant = [processor]
                else:
                    metadata.logitsprocs.non_argmax_invariant = [object()]
                self.assertFalse(permits_borrowed_logits(metadata))

    def test_orders_logits_sampling_and_next_step(self):
        for cross_stream in [False, True]:
            with self.subTest(cross_stream=cross_stream):
                trace = []
                main = SimpleNamespace(wait_event=lambda event: trace.append(("main waits", event)))
                sampler = main
                if cross_stream:
                    sampler = SimpleNamespace(wait_event=lambda event: trace.append(("sampler waits", event)))
                current = main
                policy = CaptureInputs.__new__(CaptureInputs)
                policy.runner = SimpleNamespace(device=0)
                policy.proof = SimpleNamespace(clear=lambda: None)
                policy.main = main
                policy.slot = None
                policy.logits_ready = SimpleNamespace(record=lambda stream: trace.append(("logits", stream)))
                policy.consumer_done = SimpleNamespace(record=lambda stream: trace.append(("sampled", stream)))
                policy.consumer_recorded = False
                policy.ring = SimpleNamespace(invalidate=lambda _: None, wait_pending=lambda _: None)
                policy.fixed_decode = lambda _: False
                with patch.object(torch, "npu", SimpleNamespace(current_stream=lambda _: current), create=True):
                    policy.finish()
                    current = sampler
                    policy.before_sampling()
                    policy.sampled()
                    current = main
                    self.assertFalse(policy.begin(None))
                expected = [("logits", main)]
                if cross_stream:
                    expected.append(("sampler waits", policy.logits_ready))
                self.assertEqual(trace, expected + [("sampled", sampler), ("main waits", policy.consumer_done)])

    def test_tracks_async_output_copy_stream(self):
        main = object()
        copy_stream = object()
        recorded = []

        class Event:
            def record(self, stream):
                recorded.append(stream)

        policy = CaptureInputs.__new__(CaptureInputs)
        policy.runner = SimpleNamespace(device=0, async_output_copy_stream=copy_stream)
        policy.consumer_done = Event()
        policy.consumer_recorded = False
        policy.consumer_stream = None
        with patch.object(torch, "npu", SimpleNamespace(current_stream=lambda _: main, Event=Event), create=True):
            policy.sampled(SimpleNamespace(async_copy_ready_event=object()))
        self.assertEqual(recorded, [copy_stream])
        self.assertIs(policy.consumer_stream, copy_stream)
        self.assertTrue(policy.consumer_recorded)

    def test_abort_drains_async_output_copy_stream(self):
        calls = []

        class Stream:
            def synchronize(self):
                calls.append(self.name)

        prep, main, copy_stream = (Stream() for _ in range(3))
        prep.name, main.name, copy_stream.name = "prep", "main", "copy"
        policy = CaptureInputs.__new__(CaptureInputs)
        policy.prep = prep
        policy.main = main
        policy.consumer_stream = None
        policy.runner = SimpleNamespace(async_output_copy_stream=copy_stream)
        policy.ring = SimpleNamespace(drain=lambda: calls.append("ring"))
        policy.slot = object()
        policy.proof = SimpleNamespace(clear=lambda: calls.append("proof"))
        policy.abort()
        self.assertEqual(calls, ["prep", "main", "copy", "ring", "proof"])
        self.assertIsNone(policy.slot)

    def test_native_fallback_releases_slot_and_anchor(self):
        policy = CaptureInputs.__new__(CaptureInputs)
        policy.ring = StageRing(_Completion)
        policy.main = "main"
        policy.logits_ready = _Completion()
        policy.slot = policy.ring.acquire(1, 1)
        policy.native_complete()
        self.assertFalse(policy.slot.leased)
        self.assertTrue(policy.slot.done_recorded)
        self.assertIsNone(policy.ring.anchor)
        policy.finish()
        self.assertIsNone(policy.slot)

    def test_structured_output_rejects_borrowed_logits(self):
        waits = []
        main = SimpleNamespace(wait_event=waits.append)
        policy = CaptureInputs.__new__(CaptureInputs)
        policy.proof = SimpleNamespace(matches=lambda *_: True, clear=lambda: None)
        policy.runner = SimpleNamespace(device=0, input_batch=SimpleNamespace(sampling_metadata=_greedy_metadata()))
        policy.slot = SimpleNamespace(sequence=1)
        policy.borrow_allowed = True
        policy.counts = {"identity": 0, "gather": 0}
        output = torch.arange(32, dtype=torch.float32).view(1, 32)
        policy.ring = SimpleNamespace(invalidate=lambda _: None, wait_pending=lambda _: None, acquire=lambda *_: None)
        policy.main = None
        policy.consumer_recorded = False
        policy.fixed_decode = lambda _: False
        with patch.object(torch, "npu", SimpleNamespace(current_stream=lambda _: main), create=True):
            policy.begin(SimpleNamespace(has_structured_output_requests=True))
        self.assertIs(policy.borrow_allowed, False)
        self.assertTrue(torch.equal(policy.select(output, torch.tensor([0]), output), output[[0]]))
        self.assertEqual(policy.counts, {"identity": 0, "gather": 1})

    def test_replay_barrier_falls_back_conservatively(self):
        cases = [
            (False, True, True, False, None, True),
            (True, False, True, False, None, True),
            (True, True, False, False, None, True),
            (True, True, True, True, None, True),
            (True, True, True, False, None, False),
            (True, True, True, False, SimpleNamespace(attn_params={"x": 1}, handles={}, events={}), True),
        ]
        for slot, eligible, recorded, closed, params, expected in cases:
            with self.subTest(slot=slot, eligible=eligible, recorded=recorded, closed=closed, params=params):
                self.assertIs(replay_barrier_required(slot, eligible, recorded, closed, params), expected)


if __name__ == "__main__":
    main()
