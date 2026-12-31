# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Adapt V4.1 accepted-token payloads to the shared NPU result pipeline."""

from concurrent.futures import Future

import torch
import torch.distributed as dist
from dspark_kernel import rank_local_stage
from v41_rank import DecodeRank
from v41_state import ROWS
from vllm_async_results import AsyncResults, pre_record, result_group


class PreRecordedRank(DecodeRank):
    """Use the synchronous result path to isolate the cost of lazy recording."""

    def __init__(self, group, worker):
        super().__init__(group, worker)
        try:
            pre_record(self.capture, self.verify, self.record, rank_local_stage(group, "verify V4.1 recording"))
        except BaseException:
            self.close()
            raise


class AsyncRank(PreRecordedRank):
    delivery = None
    results = None

    def __init__(self, group, worker):
        super().__init__(group, worker)
        try:
            self.results = result_group(group)
            with rank_local_stage(group, "initialize V4.1 result thread"):
                self.delivery = AsyncResults(self.device, self.results, rank_local_stage, self._slot)
        except BaseException:
            self.close()
            raise

    def _slot(self):
        return torch.empty(ROWS + 1, dtype=torch.int32, device="cpu", pin_memory=self.rank == 0)

    def _copy(self, slot):
        if self.rank == 0:
            values = self.request.values
            slot[:1].copy_(values["accepted_counts"][:1], non_blocking=True)
            slot[1:].copy_(values["accepted_ids"][0, :ROWS], non_blocking=True)

    def step(self):
        self.delivery.drain()
        if self.delivered >= self.limit:
            done = Future()
            done.set_result(())
            return done

        self.launch()
        generation = self.request.generation

        def validate():
            if generation != self.request.generation or not self.request.active:
                raise RuntimeError("Stale V4.1 decode result")

        def deliver(group, slot):
            return tuple(self.receive(group, slot, generation))

        return self.delivery.submit(self._copy, validate, deliver)

    def finish(self):
        self.delivery.drain()
        return super().finish()

    def close(self):
        try:
            if self.delivery is not None:
                self.delivery.close()
        finally:
            try:
                if self.results is not None:
                    dist.destroy_process_group(self.results)
                    self.results = None
            finally:
                super().close()
