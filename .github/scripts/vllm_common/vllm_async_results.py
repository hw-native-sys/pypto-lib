# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bounded NPU result delivery for graph workers with shared device outputs."""

from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist


def result_group(scheduler_group):
    """Keep delivery collectives independent of scheduler broadcasts."""
    return dist.new_group(ranks=dist.get_process_group_ranks(scheduler_group), backend="gloo")


def pre_record(capture, verify, record, stage):
    """Validate on all ranks before entering collective graph recording."""
    with stage:
        if not capture:
            raise ValueError("Pre-recording requires capture mode")
        verify()
    record()


class AsyncResults:
    """Single producer. Drain before reusing device outputs or retiring a request.

    The caller owns the group. The slot factory defines the host payload.
    Stage coordinates rank-local failures before delivery collectives.
    """

    def __init__(self, device, group, stage, make_slot):
        self.device = device
        self.group = group
        self.stage = stage
        self.index = 0
        self.pending = None
        self.slots = [make_slot() for _ in range(2)]
        self.events = [torch.npu.Event() for _ in self.slots]
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="npu-result")
        try:
            self.executor.submit(self._bind).result()
        except BaseException:
            self.executor.shutdown(wait=True)
            raise

    def _bind(self):
        torch.npu.set_device(self.device)
        if torch.npu.current_device() != self.device.index:
            raise RuntimeError("Failed to bind the result thread")

    def _complete(self, event, slot, validate, deliver):
        with torch.inference_mode(False):
            with self.stage(self.group, "wait for decode"):
                if torch.npu.current_device() != self.device.index:
                    raise RuntimeError("Wrong device on result thread")
                event.synchronize()
                validate()
            return deliver(self.group, slot)

    def submit(self, copy, validate, deliver):
        """Queue a copy on the producer stream. Delivery must not retain the slot."""
        if self.executor is None or self.pending is not None:
            raise RuntimeError("Expected an open, drained result pipeline")
        index = self.index % len(self.slots)
        slot, event = self.slots[index], self.events[index]
        with self.stage(self.group, "enqueue result copy"), torch.inference_mode():
            copy(slot)
            event.record(torch.npu.current_stream())
        self.pending = self.executor.submit(self._complete, event, slot, validate, deliver)
        self.index += 1
        return self.pending

    def drain(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def close(self):
        try:
            self.drain()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                self.executor = None
