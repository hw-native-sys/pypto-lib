# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Record before prefill and retire one bounded DSpark result on its own CPU group."""

from concurrent.futures import Future, ThreadPoolExecutor

import torch
import torch.distributed as dist
from dspark_kernel import rank_local_stage
from v41_rank import DecodeRank
from v41_state import ROWS


class PreRecordedRank(DecodeRank):
    """Use the synchronous result path to isolate the cost of lazy recording."""

    def __init__(self, group, worker):
        super().__init__(group, worker)
        try:
            with rank_local_stage(group, "verify V4.1 recording"):
                if not self.capture:
                    raise ValueError("Pre-recording requires capture mode")
                self.verify()
            self.record()
        except BaseException:
            self.close()
            raise


class AsyncRank(PreRecordedRank):
    """One outstanding result, two alternating destinations, one stream per rank."""

    pending = None
    executor = None
    results = None

    def __init__(self, group, worker):
        super().__init__(group, worker)
        try:
            self.index = 0
            # Scheduling a dummy batch may issue a broadcast on the DP group
            # while the result thread still needs to deliver the previous IDs.
            self.results = dist.new_group(ranks=dist.get_process_group_ranks(group), backend="gloo")
            with rank_local_stage(group, "initialize V4.1 result thread"):
                self.slots = [
                    torch.empty(ROWS + 1, dtype=torch.int32, device="cpu", pin_memory=self.rank == 0)
                    for _ in range(2)
                ]
                self.events = [torch.npu.Event() for _ in self.slots]
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v41-result")
                self.executor.submit(self._bind).result()
        except BaseException:
            self.close()
            raise

    def _bind(self):
        torch.npu.set_device(self.device)
        if torch.npu.current_device() != self.device.index:
            raise RuntimeError("Failed to bind the V4.1 result thread")

    def _complete(self, event, slot, generation):
        with torch.inference_mode(False):
            with rank_local_stage(self.results, "wait for V4.1 decode"):
                if torch.npu.current_device() != self.device.index:
                    raise RuntimeError("Wrong device on V4.1 result thread")
                event.synchronize()
                if generation != self.request.generation or not self.request.active:
                    raise RuntimeError("Stale V4.1 decode result")
            # receive copies the IDs out of the staging slot before publishing.
            return tuple(self.receive(self.results, slot, generation))

    def _settle(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def step(self):
        # Preparing the *other* slot may overlap delivery. Reusing device
        # output buffers or deciding whether to replay must wait for delivery.
        index = self.index % len(self.slots)
        slot, event = self.slots[index], self.events[index]
        self._settle()
        if self.delivered >= self.limit:
            done = Future()
            done.set_result(())
            return done

        self.launch()
        with rank_local_stage(self.group, "enqueue V4.1 result copy"), torch.inference_mode():
            if self.rank == 0:
                values = self.request.values
                slot[:1].copy_(values["accepted_counts"][:1], non_blocking=True)
                slot[1:].copy_(values["accepted_ids"][0, :ROWS], non_blocking=True)
            event.record(torch.npu.current_stream())
        self.pending = self.executor.submit(self._complete, event, slot, self.request.generation)
        self.index += 1
        return self.pending

    def finish(self):
        self._settle()
        return super().finish()

    def close(self):
        try:
            self._settle()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                self.executor = None
            try:
                if self.results is not None:
                    dist.destroy_process_group(self.results)
                    self.results = None
            finally:
                super().close()
