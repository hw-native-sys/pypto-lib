# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""vLLM Ascend owns prefill and the first sample. PyPTO owns the full DSpark step."""

import logging
from concurrent.futures import Future

import torch
import torch.distributed as dist
from v41_rank import DecodeRank
from v41_state import ROWS, check_request
from vllm.distributed import get_dp_group
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ModelRunnerOutput,
)
from vllm_ascend.worker.worker import NPUWorker

_IDLE, _PREFILL, _DECODE, _REJECT = 0, 1, 2, -1


class V41Worker(NPUWorker):
    """Serve one request on DP rank zero. All eight ranks execute the same EP steps."""

    rank_type = DecodeRank
    pre_record = False
    active = False
    pending = None

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        self.group = get_dp_group().cpu_group
        with torch.inference_mode(False):
            torch.npu.empty_cache()
            rank = self.rank_type(self.group, self)
            try:
                if rank.capture and self.vllm_config.additional_config.get("dspark_pre_record", self.pre_record):
                    rank.prepare_graph()
            except BaseException:
                try:
                    rank.close()
                except Exception:
                    logging.exception("V4.1 cleanup failed after graph preparation")
                raise
            self.fused = rank
        return result

    def start_v41(self, limit):
        if self.active or self.pending is not None:
            raise RuntimeError("Finish the previous request before starting a new one")
        self.fused.start(limit)
        self.surplus = []
        self.request = self.request_id = self.anchor = None
        self.active = True

    def finish_v41(self):
        if not self.active or self.pending is not None:
            raise RuntimeError("Finish requires an active request and a retired sampler output")
        receipt = self.fused.finish()
        self.request = self.request_id = self.anchor = None
        self.active = False
        return receipt

    def _phase(self, phase):
        with torch.inference_mode(False):
            packet = torch.tensor([phase], dtype=torch.int32, device="cpu")
            dist.broadcast(packet, src=self.fused.leader, group=self.group)
            return packet.item()

    def _native_sample(self, output):
        if isinstance(output, AsyncModelRunnerOutput):
            output = output.get_output()
        if output is not None:
            if output.req_ids != [self.request_id] or len(output.sampled_token_ids[0]) != 1:
                raise ValueError("Expected exactly one native prefill sample")
            self.anchor = int(output.sampled_token_ids[0][0])
        return output

    def _schedule(self, batch):
        scheduled = batch.num_scheduled_tokens
        if self.fused.rank != 0 or self.pending is not None or len(scheduled) != 1:
            raise ValueError("Expected one request on rank zero and no pending sample")
        rid, count = next(iter(scheduled.items()))
        if batch.scheduled_new_reqs:
            req, = batch.scheduled_new_reqs
            params = req.sampling_params
            check_request(req.prompt_token_ids, params.max_tokens)
            if (
                self.request is not None or req.req_id != rid or count != len(req.prompt_token_ids)
                or params.max_tokens != self.fused.limit or not params.ignore_eos or params.temperature != 0
            ):
                raise ValueError("Expected one full greedy prefill with a fixed output length")
            self.request, self.request_id = req, rid
            return _PREFILL

        reserved = batch.scheduled_spec_decode_tokens.get(rid, [])
        if (
            rid != self.request_id or self.anchor is None or count != 1 + len(reserved)
            or len(reserved) >= ROWS or reserved != [-1] * len(reserved)
        ):
            raise ValueError(f"Expected one anchor and up to {ROWS - 1} unused proposal slots")
        return _DECODE

    def _step(self):
        with torch.inference_mode(False):
            if not self.fused.request.active:
                self.fused.handoff(self, self.request, self.anchor)
            return self.fused.step()

    def _deliver(self, budget):
        if self.surplus:
            ids = self.surplus
        else:
            result = self._step()
            if budget == ROWS:
                return result
            # Only a partial reservation needs the result before the next
            # phase decision. Preserve the async worker's Future interface.
            self.async_delivery = isinstance(result, Future)
            ids = result.result() if self.async_delivery else result
        self.surplus = ids[budget:]
        if self.async_delivery:
            ready = Future()
            ready.set_result(ids[:budget])
            return ready
        return ids[:budget]

    def _output(self, result):
        return ModelRunnerOutput(req_ids=[self.request_id], sampled_token_ids=[result], pooler_output=[])

    def execute_model(self, scheduler_output):
        if not self.active:
            return super().execute_model(scheduler_output)
        if not scheduler_output.num_scheduled_tokens:
            if scheduler_output.finished_req_ids:
                self.model_runner.finish_requests(scheduler_output)
                self.model_runner.free_states(scheduler_output)
            return EMPTY_MODEL_RUNNER_OUTPUT
        try:
            phase = self._schedule(scheduler_output)
        except Exception:
            self._phase(_REJECT)
            raise
        # A prior graph already advanced the recurrent state for buffered IDs.
        # Keep the peers in the phase broadcast but skip the entire EP replay.
        self._phase(_IDLE if self.surplus else phase)
        if phase == _PREFILL:
            self.pending = self._native_sample(super().execute_model(scheduler_output))
        else:
            budget = scheduler_output.num_scheduled_tokens[self.request_id]
            self.pending = self._output(self._deliver(budget))
        # The scheduler calls sample_tokens separately even if execute_model
        # already produced an output. Keep exactly one output per invocation.
        return None

    def sample_tokens(self, grammar_output):
        if not self.active:
            return super().sample_tokens(grammar_output)
        if self.pending is None:
            return self._native_sample(super().sample_tokens(grammar_output))
        result, self.pending = self.pending, None
        return result

    def take_draft_token_ids(self):
        if not self.active:
            return super().take_draft_token_ids()
        if self.anchor is None:
            return None
        # The graph owns the real proposals. vLLM only reserves their slots.
        return DraftTokenIds([self.request_id], [[-1] * (ROWS - 1)])

    def execute_dummy_batch(self):
        if not self.active:
            return super().execute_dummy_batch()
        phase = self._phase(_IDLE)
        if phase == _PREFILL:
            return super().execute_dummy_batch()
        if phase == _IDLE:
            return None
        if phase != _DECODE or self.fused.rank == 0:
            raise RuntimeError(f"Invalid V4.1 phase {phase} on rank {self.fused.rank}")
        self._step()
        return None

    def shutdown(self):
        try:
            if getattr(self, "fused", None) is not None:
                self.fused.close()
                self.fused = None
        finally:
            super().shutdown()
