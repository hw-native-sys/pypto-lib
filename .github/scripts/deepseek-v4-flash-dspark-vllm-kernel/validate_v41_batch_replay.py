# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU tests with deferred stream execution and the vLLM output protocol."""

import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

_EMPTY = torch.empty
REFILL_WIDTHS = (6, 6, 6, 6, 1)

if __name__ == "__main__":
    # The standalone delayed-copy checks need only PyTorch.
    outputs = NS(
        AsyncModelRunnerOutput=object, ModelRunnerOutput=NS, DraftTokenIds=lambda ids, rows: (ids, rows)
    )
    with patch.dict(sys.modules, {"vllm.v1.outputs": outputs}):
        import v41_batch_replay as replay
else:
    import v41_batch_replay as replay


class _Pinned:
    def __init__(self, stream, shape, *, dtype, device, pin_memory):
        assert device == "cpu" and pin_memory
        self.stream = stream
        self.data = _EMPTY(shape, dtype=dtype)

    def is_pinned(self):
        return True

    def copy_(self, src, *, non_blocking):
        assert non_blocking
        self.stream.enqueue(lambda: self.data.copy_(src.data))

    def tolist(self):
        return self.data.tolist()


class _Event:
    def __init__(self, enable_timing):
        self.end = None

    def record(self, stream):
        assert self.end is None
        self.stream = stream
        self.end = len(stream.commands)
        stream.trace.append("record")

    def synchronize(self):
        self.stream.trace.append("wait")
        self.stream.run_to(self.end)
        self.end = None


class _Stream:
    def __init__(self):
        self.trace = []
        self.commands = []
        self.cursor = 0

    def enqueue(self, command):
        self.commands.append(command)

    def run_to(self, end):
        while self.cursor < end:
            self.commands[self.cursor]()
            self.cursor += 1

    def synchronize(self):
        self.trace.append("drain")
        self.run_to(len(self.commands))


def _tensor(*shape):
    return _view(torch.empty(shape, dtype=torch.int32))


def _view(data):
    return NS(
        data=data,
        shape=data.shape,
        data_ptr=data.data_ptr,
        element_size=data.element_size,
        numel=data.numel,
        size=data.size,
        dtype=data.dtype,
        device=NS(type="npu", index=0),
        is_contiguous=data.is_contiguous,
    )


class ReplayFixture(unittest.TestCase):
    def setUp(self):
        self.stream = _Stream()
        self.npu = NS(current_device=lambda: 0, current_stream=lambda: self.stream, Event=_Event)
        self.enter_patch(patch.object(replay.torch, "npu", self.npu, create=True))
        self.set_batch(5, 6)

    def enter_patch(self, context):
        self.addCleanup(context.stop)
        return context.start()

    def set_batch(self, size, width):
        self.ids = [f"req{i}" for i in range(size)]
        self.width = width
        self.values = dict(
            accepted_counts=_tensor(size), active_widths=_tensor(size), accepted_ids=_tensor(size, width)
        )
        self.batch = NS(
            scheduled_new_reqs=[],
            finished_req_ids=set(),
            preempted_req_ids=set(),
            total_num_scheduled_tokens=size * width,
            scheduled_encoder_inputs={},
            has_structured_output_requests=False,
            kv_connector_metadata=None,
            has_sync_kv_loads=False,
            ec_connector_metadata=None,
            aux_output_connector_metadata=None,
            new_block_ids_to_zero=None,
            kv_cache_block_copies=None,
            scheduled_cached_reqs=NS(
                req_ids=self.ids.copy(),
                new_block_ids=[None] * size,
                new_token_ids=[],
                num_output_tokens=[1] * size,
            ),
            num_scheduled_tokens=dict.fromkeys(self.ids, width),
            scheduled_spec_decode_tokens=dict.fromkeys(self.ids, [-1] * (width - 1)),
        )

    def set_reservations(self, batch, widths):
        batch.total_num_scheduled_tokens = sum(widths)
        batch.num_scheduled_tokens = dict(zip(self.ids, widths, strict=True))
        batch.scheduled_spec_decode_tokens = {
            rid: [-1] * (w - 1) for rid, w in zip(self.ids, widths, strict=True) if w > 1
        }

    def open(self, stop_before=128, group=None, *, first_widths=None, device_remaining=None):
        self.graph = Mock()
        self.graph.replay.side_effect = self.enqueue_step
        self.first_widths = tuple(first_widths) if first_widths is not None else (self.width,) * len(self.ids)
        with patch.object(torch, "empty", side_effect=self.pinned):
            return replay.PipelinedWorker(
                self.graph,
                self.values,
                self.ids,
                stop_before=stop_before,
                group=object() if group is None else group,
                first_widths=first_widths,
                device_remaining=device_remaining,
            )

    def pinned(self, shape, **kwargs):
        return _Pinned(self.stream, shape, **kwargs)

    def enqueue_step(self):
        step = self.graph.replay.call_count - 1
        self.stream.trace.append("replay")
        self.stream.enqueue(lambda: self.compute(step))

    def compute(self, step):
        for index in range(len(self.ids)):
            width = self.first_widths[index] if step == 0 else self.width
            self.values["active_widths"].data[index] = width
            self.values["accepted_counts"].data[index] = 1 + (step + index) % width
            self.values["accepted_ids"].data[index] = torch.arange(self.width) + 100 * step + 10 * index

    def submit(self, worker):
        self.assertIsNone(worker.execute_model(self.batch))
        return worker.sample_tokens()


class BatchReplayTests(ReplayFixture):
    def setUp(self):
        super().setUp()
        self.enter_patch(patch.object(replay.dist, "all_reduce"))

    def test_replay_next_before_wait_and_drain_odd_tail(self):
        worker = self.open()
        first, second = self.submit(worker), self.submit(worker)
        self.assertEqual(self.stream.trace, ["replay", "record", "replay", "record"])
        self.assertIsNone(first.get_kv_connector_output())
        a = first.get_output()
        self.assertEqual(self.stream.cursor, 4)
        self.assertEqual(a.req_ids, self.ids)
        self.assertEqual(
            a.sampled_token_ids, [[0], [10, 11], [20, 21, 22], [30, 31, 32, 33], [40, 41, 42, 43, 44]]
        )
        third = self.submit(worker)
        self.assertEqual(second.get_output().sampled_token_ids[-1], list(range(140, 146)))
        self.assertEqual(third.get_output().sampled_token_ids[0], [200, 201, 202])
        self.assertEqual(a.sampled_token_ids[0], [0])
        worker.close()
        self.assertEqual(self.stream.trace.count("wait"), 3)
        self.assertNotIn("drain", self.stream.trace)

    def test_refill_votes_and_enqueues_full_step_before_first_wait(self):
        widths = list(REFILL_WIDTHS)
        worker = self.open(first_widths=widths)
        widths[-1] = 6  # The caller can reuse its plan storage.
        self.assertEqual(worker.take_draft_token_ids()[1][-1], [])
        self.set_reservations(self.batch, REFILL_WIDTHS)
        first = self.submit(worker)
        self.assertEqual(worker.take_draft_token_ids()[1][-1], [-1] * 5)
        self.set_reservations(self.batch, (6,) * 5)
        self.batch.scheduled_cached_reqs.num_output_tokens = [7, 7, 7, 7, 2]
        second = self.submit(worker)
        self.assertEqual(replay.dist.all_reduce.call_count, 2)
        self.assertEqual(self.stream.trace, ["replay", "record", "replay", "record"])
        self.assertEqual(first.get_output().sampled_token_ids[-1], [40])
        self.assertEqual(second.get_output().sampled_token_ids[-1], list(range(140, 146)))
        worker.close()

    def test_mixed_reservations_only_allowed_on_declared_first_step(self):
        for change in ("default", "extra_draft", "wrong_total", "repeat"):
            with self.subTest(change=change):
                self.set_batch(5, 6)
                self.set_reservations(self.batch, REFILL_WIDTHS)
                worker = self.open(first_widths=None if change == "default" else REFILL_WIDTHS)
                if change == "extra_draft":
                    self.batch.scheduled_spec_decode_tokens["req4"] = [-1]
                elif change == "wrong_total":
                    self.batch.total_num_scheduled_tokens = 30
                elif change == "repeat":
                    self.submit(worker)
                with self.assertRaisesRegex(ValueError, "same requests"):
                    self.submit(worker)
                self.assertEqual(int(replay.dist.all_reduce.call_args.args[0][0]), 0)
                self.assertEqual(self.graph.replay.call_count, int(change == "repeat"))
                worker.close(abort=True)

    def test_mixed_output_checks_issued_width_during_retirement(self):
        self.set_reservations(self.batch, REFILL_WIDTHS)
        worker = self.open(first_widths=REFILL_WIDTHS)
        first = self.submit(worker)
        self.set_reservations(self.batch, (6,) * 5)
        self.submit(worker)
        self.first_widths = (6,) * 5  # Simulate graph controls overwritten before execution.
        with self.assertRaisesRegex(ValueError, "width"):
            first.get_output()
        worker.close(abort=True)

    def test_invalid_widths_and_device_budgets(self):
        for widths in [(6,), (6, 6, 6, 6, 2), (True,) * 5, (0,) * 5, (7,) * 5]:
            with self.assertRaisesRegex(ValueError, "first_widths"):
                self.open(first_widths=widths)
        for remaining in [(8,), (-1,) * 5, (False,) * 5, (1.5,) * 5]:
            with self.assertRaisesRegex(ValueError, "device_remaining"):
                self.open(device_remaining=remaining)

    def scheduler(self, placeholders):
        return NS(
            running=[
                NS(request_id=rid, num_output_tokens=1, num_output_placeholders=n)
                for rid, n in zip(self.ids, placeholders, strict=True)
            ]
        )

    def test_device_budget_checks_actual_total_and_caps_window_at_two(self):
        original = self.compute
        for accepted, valid in [((6, 2), True), ((2, 6), True), ((6, 3), False)]:
            with self.subTest(accepted=accepted):
                worker = self.open(first_widths=REFILL_WIDTHS, device_remaining=(8, 32, 32, 32, 32))

                def compute(step):
                    original(step)
                    self.values["accepted_counts"].data[0] = accepted[step]

                with patch.object(self, "compute", side_effect=compute):
                    self.set_reservations(self.batch, REFILL_WIDTHS)
                    self.assertTrue(worker.can_schedule(self.scheduler((0,) * 5), 10))
                    first = self.submit(worker)
                    self.set_reservations(self.batch, (6,) * 5)
                    self.assertTrue(worker.can_schedule(self.scheduler(REFILL_WIDTHS), 10))
                    second = self.submit(worker)
                    self.assertEqual(len(first.get_output().sampled_token_ids[0]), accepted[0])
                    if valid:
                        self.assertEqual(len(second.get_output().sampled_token_ids[0]), accepted[1])
                        self.assertFalse(worker.can_schedule(self.scheduler((0,) * 5), 10))
                        with self.assertRaisesRegex(ValueError, "boundary"):
                            self.submit(worker)
                    else:
                        with self.assertRaisesRegex(ValueError, "remaining budget"):
                            second.get_output()
                self.assertEqual(self.graph.replay.call_count, 2)
                worker.close(abort=True)

    def test_device_budget_drains_and_never_weakens_physical_boundary(self):
        for old, fresh, bound in [(0, 32, 128), (6, 32, 128), (8, 1, 128), (8, 32, 13)]:
            with self.subTest(old=old, fresh=fresh, bound=bound):
                self.set_batch(5, 6)
                worker = self.open(
                    stop_before=bound, first_widths=REFILL_WIDTHS, device_remaining=(old, 32, 32, 32, fresh)
                )
                self.set_reservations(self.batch, REFILL_WIDTHS)
                pending = (0,) * 5
                if old:
                    self.submit(worker)
                    pending = REFILL_WIDTHS
                    self.set_reservations(self.batch, (6,) * 5)
                    self.batch.scheduled_cached_reqs.num_output_tokens = [7, 7, 7, 7, 2]
                self.assertFalse(worker.can_schedule(self.scheduler(pending), 10))
                with self.assertRaisesRegex(ValueError, "boundary"):
                    self.submit(worker)
                self.assertEqual(self.graph.replay.call_count, int(bool(old)))
                worker.close(abort=True)

    def test_single_step_and_other_graph_widths(self):
        for size, width in [(1, 2), (8, 4)]:
            with self.subTest(size=size, width=width):
                self.set_batch(size, width)
                worker = self.open()
                ids, drafts = worker.take_draft_token_ids()
                self.assertEqual((ids, drafts), (self.ids, [[-1] * (width - 1)] * size))
                result = self.submit(worker).get_output()
                self.assertEqual(result.sampled_token_ids[0], [0])
                self.assertEqual(len(result.sampled_token_ids), size)
                worker.close()

    def test_placeholder_already_counted_and_sample_consumed_once(self):
        worker = self.open(stop_before=14)
        first = self.submit(worker)
        with self.assertRaisesRegex(RuntimeError, "pending"):
            worker.sample_tokens()
        self.batch.scheduled_cached_reqs.num_output_tokens = [7] * 5
        second = self.submit(worker)
        first.get_output()
        second.get_output()
        worker.close()

    def test_missing_sample_stops_replay(self):
        worker = self.open()
        worker.execute_model(self.batch)
        with self.assertRaisesRegex(RuntimeError, "pending"):
            worker.execute_model(self.batch)
        self.assertEqual(self.graph.replay.call_count, 1)
        worker.close(abort=True)

    def test_output_order_and_repeated_collection(self):
        worker = self.open()
        first, second = self.submit(worker), self.submit(worker)
        with self.assertRaisesRegex(RuntimeError, "out-of-order"):
            second.get_output()
        self.assertEqual(self.stream.cursor, 0)
        first.get_output()
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            first.get_output()
        with self.assertRaisesRegex(RuntimeError, "outstanding"):
            worker.close()
        second.get_output()
        worker.close()

    def test_third_submit_cannot_reuse_live_slot(self):
        worker = self.open()
        self.submit(worker)
        self.submit(worker)
        with self.assertRaisesRegex(RuntimeError, "both slots"):
            self.submit(worker)
        self.assertEqual(self.graph.replay.call_count, 2)
        worker.close(abort=True)
        self.assertEqual(self.stream.cursor, 8)

    def test_abort_invalidates_old_result_even_after_reopening_same_ids(self):
        worker = self.open()
        stale = self.submit(worker)
        worker.close(abort=True)
        fresh = self.open()
        current = self.submit(fresh)
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            stale.get_output()
        current.get_output()
        fresh.close()

    def test_closed_window_rejects_more_work(self):
        worker = self.open()
        worker.close()
        with self.assertRaisesRegex(RuntimeError, "No active"):
            worker.take_draft_token_ids()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.submit(worker)
        self.graph.replay.assert_not_called()

    def test_failed_vote_preserves_inflight_buffer_until_abort(self):
        worker = self.open()
        first = self.submit(worker)
        with patch.object(replay.dist, "all_reduce", side_effect=RuntimeError("vote failed")):
            with self.assertRaisesRegex(RuntimeError, "vote failed"):
                self.submit(worker)
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            first.get_output()
        self.assertEqual(self.graph.replay.call_count, 1)
        self.assertEqual(self.stream.cursor, 0)
        worker.close(abort=True)
        self.assertEqual(self.stream.cursor, 4)

    def test_peer_rejection_and_skew_block_the_local_graph(self):
        for field in (0, 2, 4, 6):
            with self.subTest(field=field):
                worker = self.open()

                def reject(packet, **kwargs):
                    packet[field] -= 1

                with patch.object(replay.dist, "all_reduce", side_effect=reject):
                    with self.assertRaisesRegex(RuntimeError, "Ranks rejected"):
                        self.submit(worker)
                self.graph.replay.assert_not_called()
                worker.close(abort=True)

    def test_intersecting_and_adjacent_output_views(self):
        for width in (4, 6):
            for offset in (0, 4, 5):
                with self.subTest(width=width, offset=offset):
                    self.set_batch(5, width)
                    buf = torch.empty(5 + 5 * width, dtype=torch.int32)
                    self.values["accepted_counts"] = _view(buf[:5])
                    self.values["accepted_ids"] = _view(buf[offset : offset + 5 * width].view(5, width))
                    if offset < 5:
                        with self.assertRaisesRegex(ValueError, "overlap"):
                            self.open()
                    else:
                        worker = self.open()
                        self.assertEqual(self.submit(worker).get_output().sampled_token_ids[0], [0])
                        worker.close()

    def test_pending_result_counts_toward_stop_boundary(self):
        # The first full-width step fits, the second could reach 1 + 6 + 6.
        worker = self.open(stop_before=13)
        self.submit(worker)
        self.batch.scheduled_cached_reqs.num_output_tokens[0] += 6
        with self.assertRaisesRegex(ValueError, "boundary"):
            self.submit(worker)
        self.assertEqual(self.graph.replay.call_count, 1)
        worker.close(abort=True)

    def test_changed_batch_votes_against_launch(self):
        for change in ("swap", "new_page", "copy", "load", "preempt", "finish", "short", "proposal"):
            with self.subTest(change=change):
                self.set_batch(5, 6)
                worker = self.open()
                cached = self.batch.scheduled_cached_reqs
                if change == "swap":
                    cached.req_ids.reverse()
                elif change == "new_page":
                    cached.new_block_ids[1] = ([9],)
                elif change == "copy":
                    self.batch.kv_cache_block_copies = [object()]
                elif change == "load":
                    self.batch.has_sync_kv_loads = True
                elif change == "preempt":
                    self.batch.preempted_req_ids.add("req3")
                elif change == "finish":
                    self.batch.finished_req_ids.add("req2")
                elif change == "short":
                    self.batch.num_scheduled_tokens["req0"] -= 1
                else:
                    self.batch.scheduled_spec_decode_tokens["req1"] = [7] * 5
                with self.assertRaisesRegex(ValueError, "same requests"):
                    self.submit(worker)
                self.assertEqual(int(replay.dist.all_reduce.call_args.args[0][0]), 0)
                self.graph.replay.assert_not_called()
                worker.close(abort=True)

    def test_wrong_stream_and_rebound_output(self):
        worker = self.open()
        with patch.object(self.npu, "current_stream", return_value=_Stream()):
            with self.assertRaisesRegex(RuntimeError, "stream changed"):
                self.submit(worker)
        self.graph.replay.assert_not_called()
        worker.close(abort=True)
        worker = self.open()
        self.values["accepted_ids"] = _tensor(5, 6)
        with self.assertRaisesRegex(ValueError, "rebound"):
            self.submit(worker)
        self.graph.replay.assert_not_called()
        worker.close(abort=True)

    def test_partial_copy_failure_needs_stream_drain(self):
        worker = self.open()
        with patch.object(worker.slots[0].host[1], "copy_", side_effect=RuntimeError("copy failed")):
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                self.submit(worker)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            worker.close()
        worker.close(abort=True)
        self.assertEqual(self.stream.cursor, 2)

    def test_invalid_output_never_reaches_scheduler(self):
        for name, value in [
            ("accepted_counts", 0),
            ("accepted_counts", 7),
            ("active_widths", 5),
            ("accepted_ids", 129280),
        ]:
            with self.subTest(name=name, value=value):
                worker = self.open()
                result = self.submit(worker)
                original = self.compute

                def bad_step(step):
                    original(step)
                    self.values[name].data.fill_(value)

                with patch.object(self, "compute", side_effect=bad_step):
                    with self.assertRaises(ValueError):
                        result.get_output()
                worker.close(abort=True)


if __name__ == "__main__":
    unittest.main()
