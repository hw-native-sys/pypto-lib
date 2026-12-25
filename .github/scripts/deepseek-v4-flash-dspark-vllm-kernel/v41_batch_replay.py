# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Two ordered V4.1 DSpark replays for an already resident, fixed vLLM batch."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum, auto

import torch
import torch.distributed as dist
from vllm.v1.outputs import AsyncModelRunnerOutput, DraftTokenIds, ModelRunnerOutput

_FIELDS = ("accepted_counts", "active_widths", "accepted_ids")
_VOCAB_SIZE = 129280


class _NextVote(Enum):
    ADMISSION = auto()
    BOUNDARY = auto()
    NONE = auto()


@dataclass
class _Slot:
    host: tuple[torch.Tensor, ...]
    ready: torch.npu.Event


class _DeferredTokens(AsyncModelRunnerOutput):
    def __init__(self, window, step):
        self.window = window
        self.step = step

    def get_kv_connector_output(self):
        return None

    def get_output(self):
        return self.window._retire(self.step)


class PipelinedWorker:
    """Delegate the fixed decode interval of a V1 worker to a captured graph.

    The owner keeps the graph, input addresses and KV pages fixed. All ranks
    enter execute_model in the same order on a dedicated CPU process group.
    Each instance owns one batch generation and cannot be reopened.

    first_widths identifies already-bound rows without drafts on step zero.
    Pass device_remaining only when the scheduler authorizes both reservations
    and the graph itself clips token and state updates to each row's budget.
    """

    @torch.inference_mode(False)
    def __init__(
        self, graph, values, request_ids, *, stop_before, group, first_widths=None, device_remaining=None
    ):
        self.ids = tuple(request_ids)
        batch = len(self.ids)
        if (
            not batch
            or len(set(self.ids)) != batch
            or any(not isinstance(rid, str) or not rid for rid in self.ids)
        ):
            raise ValueError("Expected distinct, nonempty request IDs")
        if group is None or type(stop_before) is not int:
            raise ValueError("Expected an explicit CPU process group and integer output limit")
        self.graph = graph
        self.values = values
        self.sources = tuple(values[name] for name in _FIELDS)
        self.device = self.sources[0].device
        self.width = self.sources[2].size(-1)
        if self.device.type != "npu" or self.width < 2:
            raise ValueError("Expected an NPU DSpark graph with at least one draft token")
        self._full_widths = (self.width,) * batch
        self._first_widths = self._full_widths if first_widths is None else tuple(first_widths)
        if len(self._first_widths) != batch or any(
            type(w) is not int or w not in (1, self.width) for w in self._first_widths
        ):
            raise ValueError("Expected first_widths of 1 or the graph width for each request")
        self._remaining = None
        self._device_steps = None
        if device_remaining is not None:
            self._remaining = tuple(device_remaining)
            if len(self._remaining) != batch or any(type(n) is not int or n < 0 for n in self._remaining):
                raise ValueError("Expected nonnegative integer device_remaining for each request")
            # Reserve the worst case before any results are available. Only
            # the last replay in this two-step window may exhaust a row.
            if not all(self._remaining):
                self._device_steps = 0
            elif all(n > w for n, w in zip(self._remaining, self._first_widths, strict=True)):
                self._device_steps = 2
            else:
                self._device_steps = 1
        self.shapes = ((batch,), (batch,), (batch, self.width))
        self.addresses = tuple(t.data_ptr() for t in self.sources)
        self.owner = threading.get_ident()
        self.stream = torch.npu.current_stream()
        self._check_device()
        self._check_outputs()
        spans = sorted(
            (start, start + tensor.numel() * tensor.element_size())
            for start, tensor in zip(self.addresses, self.sources, strict=True)
        )
        if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
            raise ValueError("Captured output byte ranges overlap")
        self.stop_before = stop_before
        self.group = group
        self.vote = torch.tensor(
            [1, 0, 0, batch, -batch, self.width, -self.width], dtype=torch.int64, device="cpu"
        )
        self.slots = []
        for _ in range(2):
            host = tuple(
                torch.empty(s, dtype=torch.int32, device="cpu", pin_memory=True) for s in self.shapes
            )
            if not all(t.is_pinned() for t in host):
                raise RuntimeError("DSpark replay needs pinned readback slots")
            self.slots.append(_Slot(host, torch.npu.Event(enable_timing=False)))
        self.issued = self.retired = 0
        self.pending = None
        self.closed = self.failed = False
        self._next_vote = _NextVote.NONE

    def _check_device(self):
        if (
            threading.get_ident() != self.owner
            or torch.npu.current_device() != self.device.index
            or torch.npu.current_stream() != self.stream
        ):
            raise RuntimeError("Replay owner, device or stream changed")

    def _check_outputs(self):
        for name, tensor, shape, address in zip(
            _FIELDS, self.sources, self.shapes, self.addresses, strict=True
        ):
            if (
                self.values[name] is not tensor
                or tensor.data_ptr() != address
                or tensor.device != self.device
                or tensor.dtype != torch.int32
                or tuple(tensor.shape) != shape
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"Invalid or rebound captured output {name}")

    def _widths(self, step):
        return self._first_widths if step == 0 else self._full_widths

    def _fits(self, counts):
        # The physical KV / scheduler bound still needs full-width space.
        # V1 already counts placeholders for any prior uncollected step.
        return (
            (self._device_steps is None or self.issued < self._device_steps)
            and len(counts) == len(self.ids)
            and all(0 <= n and n + self.width < self.stop_before for n in counts)
        )

    def can_schedule(self, scheduler, max_steps):
        """Agree on the boundary before V1 reserves another batch of placeholders."""
        error = None
        decision = False
        try:
            self._check_device()
            if tuple(req.request_id for req in scheduler.running) != self.ids:
                raise RuntimeError("Replay request order changed before scheduling")
            counts = [req.num_output_tokens + req.num_output_placeholders for req in scheduler.running]
            decision = self.issued < max_steps and self._fits(counts)
        except BaseException as exc:
            error = exc
        return self._agree(decision, error)

    def _agree(self, proceed, error=None):
        # A peer's shorter window is a normal drain. A broken binding is fatal.
        vote = torch.tensor(-1 if error is not None else int(proceed), dtype=torch.int32, device="cpu")
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.group)
        if error is not None:
            raise error
        decision = vote.item()
        if decision < 0:
            raise RuntimeError("Peer rejected the replay window")
        return bool(decision)

    def _admit(self, batch):
        self._check_device()
        if self.closed or self.failed or self.pending is not None or self.issued - self.retired >= 2:
            raise RuntimeError("Replay window closed, sample pending or both slots in use")
        self._check_outputs()
        cached = batch.scheduled_cached_reqs
        reservations = dict(zip(self.ids, self._widths(self.issued), strict=True))
        if (
            batch.preempted_req_ids
            or batch.finished_req_ids
            or batch.scheduled_new_reqs
            or batch.total_num_scheduled_tokens != sum(reservations.values())
            or batch.scheduled_encoder_inputs
            or batch.has_structured_output_requests
            or batch.kv_connector_metadata is not None
            or batch.has_sync_kv_loads
            or batch.ec_connector_metadata is not None
            or batch.aux_output_connector_metadata is not None
            or batch.new_block_ids_to_zero
            or batch.kv_cache_block_copies
            or tuple(cached.req_ids) != self.ids
            or cached.new_token_ids
            or len(cached.new_block_ids) != len(self.ids)
            or any(cached.new_block_ids)
            or batch.num_scheduled_tokens != reservations
            or batch.scheduled_spec_decode_tokens
            != {rid: [-1] * (w - 1) for rid, w in reservations.items() if w > 1}
        ):
            raise ValueError("Expected the same requests, KV pages and planned draft reservations")
        if not self._fits(cached.num_output_tokens):
            raise ValueError("Replay might reach the stop or KV boundary")

    def _vote_admission(self, error):
        # Neither a rejection nor a failed collective permits a follow-up vote.
        self._next_vote = _NextVote.NONE
        self.failed = True
        # A single MIN reduction checks both admission and a common step and shape.
        self.vote[0], self.vote[1], self.vote[2] = int(error is None), self.issued, -self.issued
        dist.all_reduce(self.vote, op=dist.ReduceOp.MIN, group=self.group)
        if error is not None:
            raise error
        ok, *bounds = self.vote.tolist()
        if not ok or bounds[::2] != [-n for n in bounds[1::2]]:
            raise RuntimeError("Ranks rejected the batch or disagreed on the replay step")
        self._next_vote = _NextVote.BOUNDARY

    def execute_model(self, scheduler_output):
        """Vote before enqueue, then record the slot event after every copy."""
        error = None
        try:
            self._admit(scheduler_output)
        except BaseException as exc:
            error = exc
        self._vote_admission(error)

        slot = self.slots[self.issued % 2]
        self.graph.replay()
        for dst, src in zip(slot.host, self.sources, strict=True):
            dst.copy_(src, non_blocking=True)
        slot.ready.record(self.stream)
        self.pending = _DeferredTokens(self, self.issued)
        self.issued += 1
        self.failed = False

    def sample_tokens(self, grammar_output=None):
        """Return immediately so the vLLM batch queue can submit the next step."""
        self._check_device()
        if self.closed or self.failed or self.pending is None or grammar_output is not None:
            raise RuntimeError("Expected one pending unstructured DSpark sample")
        result, self.pending = self.pending, None
        return result

    def take_draft_token_ids(self):
        if self.closed or self.failed:
            raise RuntimeError("No active replay window")
        # The proposals stay on device. vLLM only needs the number of placeholders.
        return DraftTokenIds(list(self.ids), [[-1] * (w - 1) for w in self._widths(self.issued)])

    def _retire(self, step):
        self._check_device()
        if self.closed or self.failed or step != self.retired or step >= self.issued:
            raise RuntimeError("Stale or out-of-order replay output")
        self.failed = True
        slot = self.slots[step % 2]
        slot.ready.synchronize()
        counts, widths, tokens = (t.tolist() for t in slot.host)
        rows = []
        for count, width, ids, expected in zip(counts, widths, tokens, self._widths(step), strict=True):
            if width != expected or not 1 <= count <= width:
                raise ValueError("Invalid DSpark width or acceptance count")
            row = ids[:count]
            if any(token < 0 or token >= _VOCAB_SIZE for token in row):
                raise ValueError("Invalid DSpark token")
            rows.append(row)
        if self._remaining is not None:
            remaining = tuple(n - count for n, count in zip(self._remaining, counts, strict=True))
            if any(n < 0 for n in remaining):
                raise ValueError("Device accepted more tokens than the remaining budget")
            self._remaining = remaining
        output = ModelRunnerOutput(req_ids=list(self.ids), sampled_token_ids=rows, pooler_output=[])
        self.retired += 1
        self.failed = False
        return output

    def close(self, *, abort=False):
        """Drain partial copies on failure before releasing the graph or host slots."""
        if abort:
            # A peer can reject handoff after this rank has already closed.
            self.failed = True
        if self.closed:
            return
        if abort:
            # A callback may have changed the current stream before failing.
            self.stream.synchronize()
        else:
            self._check_device()
            if self.failed or self.issued != self.retired:
                raise RuntimeError("Retire outstanding outputs or abort the replay window")
        self.pending = None
        self.closed = True
        self.slots.clear()
        self.sources = ()
        self.graph = self.values = None


def run_replay_window(core, window, *, max_steps, deliver, handoff):
    """Drive an exclusive V1 UniProc decode interval and return the tail owner's result.

    Call between engine iterations, after the first token, with an empty queue.
    Each rank supplies a safe step budget for its current KV pages. The owner
    must transfer the resident state before continuing ordinary decoding.
    """
    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    executor = core.model_executor
    scheduler = core.scheduler

    def agree_ready(check):
        error = None
        try:
            check()
        except BaseException as exc:
            error = exc
        window._agree(True, error)

    def check_entry():
        if (
            not isinstance(executor, UniProcExecutor)
            or not core.async_scheduling
            or core.batch_queue_size != 2
            or core.batch_queue is None
            or core.batch_queue
            or scheduler.pause_state != PauseState.UNPAUSED
            or getattr(scheduler, "_v41_replay_aborted", False)
            or any(req.num_output_placeholders for req in scheduler.running)
            or type(max_steps) is not int
            or max_steps < 0
            or window.issued
            or window.closed
            or window.failed
        ):
            raise ValueError("Expected a fresh window, idle two-slot async UniProc queue and step budget")

    def prepare_drain():
        # PAUSED_ALL hides unfinished requests without consuming a schedule.
        scheduler.set_pause_state(PauseState.PAUSED_ALL)
        if scheduler.has_requests():
            raise RuntimeError("Unexpected scheduler work during replay drain")
        if len(core.batch_queue) != window.issued - window.retired or len(core.batch_queue) > 1:
            raise RuntimeError("Unexpected outstanding replay results")

    def prepare_handoff():
        window.close()
        executor.driver_worker = original
        scheduler.set_pause_state(PauseState.UNPAUSED)

    def step(*, draining=False):
        window._next_vote = _NextVote.BOUNDARY if draining else _NextVote.ADMISSION
        try:
            outputs, executed = core.step_with_batch_queue()
            if window._next_vote == _NextVote.ADMISSION:
                raise RuntimeError("Scheduler skipped replay admission")
            core.post_step(executed)
            if outputs is not None:
                deliver(outputs)
        except BaseException as exc:
            # Cancellation must also reject the pending vote before propagating.
            if window._next_vote == _NextVote.ADMISSION:
                # The peer may already be waiting in execute_model.
                window._vote_admission(exc)
            elif window._next_vote == _NextVote.BOUNDARY:
                window._agree(False, exc)
            raise

    agree_ready(check_entry)
    original = executor.driver_worker
    try:
        executor.driver_worker = window
        while window.can_schedule(scheduler, max_steps):
            step()
        agree_ready(prepare_drain)
        if core.batch_queue:
            step(draining=True)
        agree_ready(prepare_handoff)
    except BaseException:
        # The queue was empty on entry. Dropping our futures cannot roll back
        # the scheduler's reservations or device state, even on the peer.
        scheduler._v41_replay_aborted = True
        core.batch_queue.clear()
        executor.driver_worker = original
        try:
            scheduler.set_pause_state(PauseState.PAUSED_ALL)
        finally:
            window.close(abort=True)
        raise
    return handoff(core)
