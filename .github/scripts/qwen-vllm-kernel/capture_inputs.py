# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kernel input preparation with bounded pinned sources and device ordering."""

from contextlib import nullcontext
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from capture_overlap import IdentityProof, StageRing


def _npu(tensor):
    return isinstance(tensor, torch.Tensor) and tensor.device.type in ("npu", "privateuseone")


def permits_borrowed_logits(metadata):
    if not (metadata.all_greedy and metadata.no_penalties
            and metadata.allowed_token_ids_mask is None and not metadata.bad_words_token_ids
            and metadata.max_num_logprobs is None and not getattr(metadata, "logprob_token_ids", None)):
        return False
    for processor in metadata.logitsprocs.non_argmax_invariant:
        name = type(processor).__name__
        builtin = sys.modules.get("vllm.v1.sample.logits_processor.builtin")
        if builtin is None or type(processor) is not getattr(builtin, name, None):
            return False
        if not ((name == "LogitBiasLogitsProcessor" and not processor.biases)
                or (name == "MinTokensLogitsProcessor" and not processor.min_toks)
                or (name == "ThinkingTokenBudgetLogitsProcessor" and not processor.is_enabled)):
            return False
    return True


class PinnedCopies(TorchDispatchMode):
    """Snapshot every H2D source in the prepared step, including vendor copies."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is torch.ops.aten.copy_.default and _npu(args[0]) and args[1].device.type == "cpu":
            source = self.owner.snapshot(args[1])
            return func(args[0], source, non_blocking=True)
        if func is torch.ops.aten._to_copy.default and args[0].device.type == "cpu":
            device = kwargs.get("device")
            if device is not None and torch.device(device).type in ("npu", "privateuseone"):
                source = self.owner.snapshot(args[0])
                return func(source, **(kwargs | {"non_blocking": True}))
        return func(*args, **kwargs)


class CaptureInputs:
    def __init__(self, runner, capacity=4):
        self.runner = runner
        self.ring = StageRing(torch.npu.Event, capacity)
        self.proof = IdentityProof()
        self.prep = torch.npu.Stream(device=runner.device)
        self.main = None
        self.slot = None
        self.cursor = 0
        self.preparing = False
        self.generation = 0
        self.logits_ready = torch.npu.Event()
        self.logits_recorded = False
        self.consumer_done = torch.npu.Event()
        self.consumer_recorded = False
        self.consumer_stream = None
        self.borrow_allowed = False
        self.counts = {"prepared": 0, "safe": 0, "gather": 0, "identity": 0, "backpressure": 0}

    def decode_ready(self):
        return self.runner.record_only_verified

    def fixed_decode(self, scheduler):
        runner = self.runner
        batch = runner.input_batch
        return (self.decode_ready() and batch.num_reqs == 16
                and scheduler.total_num_scheduled_tokens == 16
                and not scheduler.scheduled_new_reqs
                and not scheduler.scheduled_spec_decode_tokens
                and all(value == 1 for value in scheduler.num_scheduled_tokens.values())
                and runner.pcp_size == runner.dcp_size == 1
                and not runner.use_async_spec_decode and runner.speculative_config is None
                and not runner.uses_mrope and runner.uses_xdrope_dim == 0
                and not runner.use_compress and not runner.lora_config
                and runner.num_accepted_tokens_event is None
                and batch.prev_sampled_token_ids is not None)

    def begin(self, scheduler):
        self.proof.clear()
        self.borrow_allowed = not getattr(scheduler, "has_structured_output_requests", True)
        main = torch.npu.current_stream(self.runner.device)
        changed = self.main is not None and main != self.main
        # Sampling may run on a different stream even when MAIN is unchanged.
        if self.consumer_recorded:
            main.wait_event(self.consumer_done)
        if changed:
            self.ring.wait_pending(main)
        self.main = main
        if not self.fixed_decode(scheduler):
            self.ring.invalidate("prefill or unsupported decode")
            self.ring.wait_pending(main)
            return False
        self.slot = self.ring.acquire(int(main.stream_id), self.generation)
        if self.slot is None:
            self.counts["backpressure"] += 1
            self.ring.drain()
            self.slot = self.ring.acquire(int(main.stream_id), self.generation)
        self.cursor = 0
        return True

    def snapshot(self, source):
        slot = self.slot
        if slot is None or not slot.leased:
            raise RuntimeError("H2D copy escaped its staging source lease")
        index = self.cursor
        self.cursor += 1
        if index >= 64:
            raise RuntimeError("capture preparation exceeded its bounded H2D source contract")
        if index == len(slot.snapshots):
            slot.snapshots.append(torch.empty_like(source, device="cpu", pin_memory=True))
        snapshot = slot.snapshots[index]
        if snapshot.shape != source.shape or snapshot.dtype != source.dtype:
            snapshot = torch.empty_like(source, device="cpu", pin_memory=True)
            slot.snapshots[index] = snapshot
        snapshot.copy_(source)
        return snapshot

    def prepare(self, native, *args, **kwargs):
        if (self.slot is None or self.ring.anchor is None
                or not permits_borrowed_logits(self.runner.input_batch.sampling_metadata)):
            self.counts["safe"] += 1
            return native(*args, **kwargs)
        with torch.npu.stream(self.prep):
            self.prep.wait_event(self.ring.anchor)
            self.preparing = True
            try:
                result = native(*args, **kwargs)
            finally:
                self.preparing = False
                self.slot.ready.record(self.prep)
                self.slot.ready_recorded = True
        self.main.wait_event(self.slot.ready)
        self._retain(result)
        self.counts["prepared"] += 1
        return result

    def _retain(self, value):
        if _npu(value):
            value.record_stream(self.main)
        elif isinstance(value, (tuple, list)):
            for child in value:
                self._retain(child)
        elif isinstance(value, dict):
            for child in value.values():
                self._retain(child)

    def input_ids_context(self):
        return torch.npu.stream(self.main) if self.preparing else nullcontext()

    def produce_indices(self, starts, scheduled, host_starts):
        # Keep a host-visible mutation counter even inside inference_mode.
        with torch.inference_mode(False):
            indices = starts - 1
        if self.slot is not None:
            self.proof.produced(indices, scheduled, host_starts, self.slot.sequence)
        return indices

    def stage_complete(self):
        if self.slot is not None:
            self.ring.staged(self.slot, self.main)

    def native_complete(self):
        self.stage_complete()
        self.ring.invalidate("native model fallback")

    def select(self, hidden, indices, output):
        runner = self.runner
        metadata = runner.input_batch.sampling_metadata
        safe = (self.slot is not None and self.borrow_allowed
                and self.decode_ready() and not runner.with_prefill
                and self.proof.matches(indices, 16, self.slot.sequence)
                and hidden is not None and hidden.dtype == torch.float32
                and hidden.shape == output.shape and hidden.stride() == output.stride()
                and hidden.data_ptr() == output.data_ptr() and hidden.is_contiguous()
                and permits_borrowed_logits(metadata))
        self.counts["identity" if safe else "gather"] += 1
        return hidden if safe else hidden[indices]

    def finish(self):
        if self.slot is not None and self.slot.leased:
            raise RuntimeError("prepared kernel inputs were never staged")
        self.slot = None
        # Staging completes before replay, not after logits production.
        self.logits_ready.record(self.main)
        self.logits_recorded = True

    def before_sampling(self):
        stream = torch.npu.current_stream(self.runner.device)
        if self.logits_recorded and stream != self.main:
            stream.wait_event(self.logits_ready)
        self.logits_recorded = False

    def sampled(self, output=None):
        copy_stream = getattr(self.runner, "async_output_copy_stream", None)
        if (output is not None and getattr(output, "async_copy_ready_event", None) is not None
                and copy_stream is not None):
            self.consumer_stream = copy_stream
        else:
            self.consumer_stream = torch.npu.current_stream(self.runner.device)
        try:
            self.consumer_done.record(self.consumer_stream)
        except BaseException as primary:
            try:
                self.abort()
            except BaseException as cleanup:
                raise primary from cleanup
            raise
        self.consumer_recorded = True

    def abort(self):
        # An exception may occur after enqueue but before either normal event.
        # Fence only owned streams on this exceptional path before recycling.
        self.prep.synchronize()
        if self.main is not None:
            self.main.synchronize()
        if self.consumer_stream is not None and self.consumer_stream != self.main:
            self.consumer_stream.synchronize()
        copy_stream = getattr(self.runner, "async_output_copy_stream", None)
        if (copy_stream is not None and copy_stream != self.main
                and copy_stream != self.consumer_stream):
            copy_stream.synchronize()
        self.ring.drain()
        self.slot = None
        self.logits_recorded = False
        self.consumer_recorded = False
        self.proof.clear()

    def reset(self):
        self.abort()
        self.generation += 1

    def close(self):
        self.abort()
        self.ring.close()


class EagerInputs(CaptureInputs):
    def decode_ready(self):
        # First decode constructs the kernel on MAIN without a staging lease.
        kernel = self.runner.model.kernel
        return kernel is not None and not kernel.closed
