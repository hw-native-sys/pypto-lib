# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Own a single TP1, EP8 KERNEL worker for the lifetime of a native vLLM model."""

import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from dspark_kernel import DSparkRankKernel, dspark_ring_heap, load_dspark_kernel, rank_local_stage
from prepare_v41 import check_layout, specialize
from pypto import torch as pypto_torch
from pypto.runtime.kernel.context import get_process_kernel_state
from v41_kv import capture_pages
from v41_state import RANKS, ROWS, RequestState, accepted_tokens, check_limit
from v41_weights import stage_weights


def restore_decode(directory, scratch, digest):
    """The digest is supplied by the operator independently of the directory."""
    pointer = json.loads((directory / "kernel.json").read_text())
    if pointer.get("routed_w13_layout") != "native_w13":
        raise ValueError("V4.1 mixed decode requires a native_w13 graph")
    fused = specialize("native_w13")
    if fused.DECODE_SEQ != ROWS:
        raise ValueError("V4.1 worker and model disagree on DSpark width")
    artifact = load_dspark_kernel(directory, scratch, "decode", native_w13_sha256=digest, draft_tokens=ROWS - 1)
    check_layout(artifact, fused, "native_w13")
    return artifact


class DecodeRank:
    def __init__(self, group, worker):
        self.group = group
        self.rank = dist.get_rank(group)
        self.leader = dist.get_global_rank(group, 0)
        self.device = torch.device("npu", worker.local_rank)
        self.graph = self.kernel = self.request = self.runtime = None
        self.bindings = {}
        self.scratch = None
        self.limit = None
        self.accepted = []
        self.delivered_ids = []
        self.delivered = 0
        self.runner = worker.model_runner
        try:
            with rank_local_stage(group, "restore V4.1 decode"):
                if dist.get_world_size(group) != RANKS or str(dist.get_backend(group)) != "gloo":
                    raise ValueError("V4.1 requires a CPU Gloo group spanning all eight EP ranks")
                mode = os.environ["DSPARK_V41_MODE"]
                if mode not in ("eager", "capture"):
                    raise ValueError("Expected eager or capture mode")
                self.capture = mode == "capture"
                policies = {"0": False, "1": True, "bounded": "bounded"}
                self.allow_requantize = policies[os.environ["DSPARK_V41_REQUANTIZE"]]
                model = self.runner.get_model()
                self.language_model = model.language_model
                checkpoint = Path(worker.vllm_config.model_config.model)
                self.scratch = TemporaryDirectory(prefix="dspark-v41-")
                torch.npu.config.allow_internal_format = True
                pypto_torch.init(
                    device=worker.local_rank, runtime="host_build_graph", platform="a5",
                    ring_task_window=131072, ring_dep_pool=131072, ring_heap=dspark_ring_heap("host_build_graph"),
                )
                self.runtime = get_process_kernel_state()
                artifact = restore_decode(
                    Path(os.environ["DSPARK_V41_DECODE"]), Path(self.scratch.name), os.environ["DSPARK_V41_SHA256"],
                )
            self.kernel = DSparkRankKernel(artifact, group, worker.local_rank, language_model=self.language_model)
            weights, self.bindings = stage_weights(self.kernel, checkpoint, model, group, self.rank, self.device)
            with rank_local_stage(group, "reserve V4.1 request buffers"):
                self.request = RequestState(checkpoint, self.kernel, self.rank, self.device, weights)
                torch.npu.synchronize()
        except BaseException:
            try:
                self.close()
            except Exception:
                logging.exception("V4.1 cleanup failed during initialization")
            raise

    def start(self, limit):
        check_limit(limit)
        if self.limit is not None or self.request.active:
            raise RuntimeError("A V4.1 request is already active")
        self.limit = limit
        self.delivered = 1
        self.accepted = []
        self.delivered_ids = []

    def verify(self):
        if self.runner.get_model().language_model is not self.language_model:
            raise RuntimeError("The native model changed. Recreate the worker before decoding.")
        self.kernel.native_w13.verify()
        for binding in self.bindings.values():
            binding.verify()
        self.request.verify()

    def handoff(self, worker, request, anchor):
        with rank_local_stage(self.group, "transfer native prefill state"):
            self.verify()
            prompt = pages = None
            if self.rank == 0:
                prompt = list(request.prompt_token_ids)
                pages = capture_pages(worker, request)
            self.request.begin(prompt, anchor, pages, allow_requantize=self.allow_requantize)
            torch.npu.synchronize()

    def prepare_graph(self):
        """Record the decode graph during engine warmup, before any request."""
        from vllm_async_results import pre_record

        pre_record(self.capture, self.verify, self.record, rank_local_stage(self.group, "verify V4.1 recording"))

    def record(self):
        if self.graph is None:
            with rank_local_stage(self.group, "capture V4.1 decode"):
                self.runtime.drain()
                with torch.inference_mode():
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph):
                        self.kernel.submit(self.request.values)
                    torch.npu.synchronize()
            # A peer may have failed during capture. Publish only after the
            # group has agreed, outside the recording context.
            self.graph = graph

    def launch(self):
        with rank_local_stage(self.group, "verify V4.1 replay owners"):
            if not self.request.active or self.limit is None:
                raise RuntimeError("Cannot decode before native prefill")
            self.verify()
        if self.capture:
            self.record()
        with rank_local_stage(self.group, "launch V4.1 decode"):
            if self.capture:
                with torch.inference_mode():
                    self.graph.replay()
            else:
                self.kernel.submit(self.request.values)

    def receive(self, group, payload, generation):
        dist.broadcast(payload, src=self.leader, group=group)
        count, *tokens = payload.tolist()
        ids = accepted_tokens(count, tokens)
        if generation != self.request.generation or not self.request.active:
            raise RuntimeError("Stale V4.1 decode result")
        self.accepted.append(count)
        result = ids[:self.limit - self.delivered]
        self.delivered_ids.extend(result)
        self.delivered += len(result)
        return result

    def step(self):
        if self.delivered >= self.limit:
            return []
        self.launch()
        with rank_local_stage(self.group, "read V4.1 accepted tokens"):
            torch.npu.synchronize()
            payload = torch.empty(ROWS + 1, dtype=torch.int32, device="cpu")
            if self.rank == 0:
                payload[0].copy_(self.request.values["accepted_counts"][0])
                payload[1:].copy_(self.request.values["accepted_ids"][0, :ROWS])
        return self.receive(self.group, payload, self.request.generation)

    def finish(self):
        if self.limit is None:
            raise RuntimeError("No V4.1 request to retire")
        used = self.request.active
        if used:
            self.request.finish(self.request.generation)
        self.limit = None
        return {
            "rank": self.rank, "generation": self.request.generation, "accepted_counts": self.accepted,
            "delivered_ids": self.delivered_ids,
            "reencoded_groups": self.request.reencoded if used else 0,
        }

    def close(self):
        error = None

        def attempt(action):
            nonlocal error
            try:
                action()
            except Exception as exc:
                if error is None:
                    error = exc
                else:
                    logging.exception("Additional V4.1 cleanup failure")
                return False
            return True

        # Runtime close independently retires submissions. Keep device owners
        # alive for a retry if the stream or graph could not be retired.
        if self.runtime is not None:
            synchronized = attempt(torch.npu.synchronize)
            if synchronized and self.graph is not None and attempt(self.graph.reset):
                self.graph = None
            if attempt(self.runtime.close) and error is None:
                self.runtime = None
        if self.runtime is None:
            self.request = self.kernel = self.language_model = self.runner = None
            self.bindings.clear()
        if self.scratch is not None and attempt(self.scratch.cleanup):
            self.scratch = None
        if error is not None:
            raise error
