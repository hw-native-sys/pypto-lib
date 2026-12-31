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
from v41_state import RANKS, ROWS, RequestState, accepted_tokens
from v41_weights import stage_weights


def restore_decode(directory, scratch, digest):
    """The digest is supplied by the operator independently of the directory."""
    pointer = json.loads((directory / "kernel.json").read_text())
    if pointer.get("routed_w13_layout") != "native_w13":
        raise ValueError("V4.1 mixed decode requires a native_w13 graph")
    fused = specialize("native_w13")
    artifact = load_dspark_kernel(directory, scratch, "decode", native_w13_sha256=digest)
    check_layout(artifact, fused, "native_w13")
    return artifact


class DecodeRank:
    make_state = staticmethod(RequestState)

    def __init__(self, group, worker):
        self.group = group
        self.rank = dist.get_rank(group)
        self.leader = dist.get_global_rank(group, 0)
        self.device = worker.device
        self.graph = self.eager = self.kernel = self.request = self.runtime = None
        self.bindings = {}
        self.scratch = None
        self.limit = None
        self.accepted = []
        self.delivered = 0
        self.runner = worker.model_runner
        try:
            with rank_local_stage(group, "restore V4.1 decode"):
                if dist.get_world_size(group) != RANKS or str(dist.get_backend(group)) != "gloo":
                    raise ValueError("V4.1 requires a CPU Gloo group spanning all eight EP ranks")
                # TP-local rank can be zero for every DP process. vLLM has already
                # mapped and selected the visible NPU, including per-process masks.
                device_index = self.device.index
                if self.device.type != "npu" or device_index is None or torch.npu.current_device() != device_index:
                    raise ValueError(f"vLLM worker device {self.device} is not the active NPU")
                mode = os.environ["DSPARK_V41_MODE"]
                if mode not in ("eager", "capture"):
                    raise ValueError("Expected eager or capture mode")
                self.capture = mode == "capture"
                self.allow_requantize = os.environ["DSPARK_V41_REQUANTIZE"] == "1"
                model = self.runner.get_model()
                self.language_model = model.language_model
                checkpoint = Path(worker.vllm_config.model_config.model)
                self.scratch = TemporaryDirectory(prefix="dspark-v41-")
                torch.npu.config.allow_internal_format = True
                pypto_torch.init(
                    device=device_index, runtime="host_build_graph", platform="a5",
                    ring_task_window=131072, ring_dep_pool=131072, ring_heap=dspark_ring_heap("host_build_graph"),
                )
                self.runtime = get_process_kernel_state()
                artifact = restore_decode(
                    Path(os.environ["DSPARK_V41_DECODE"]), Path(self.scratch.name), os.environ["DSPARK_V41_SHA256"],
                )
            self.kernel = DSparkRankKernel(artifact, group, device_index, language_model=self.language_model)
            weights, self.bindings = stage_weights(self.kernel, checkpoint, model, group, self.rank, self.device)
            with rank_local_stage(group, "reserve V4.1 request buffers"):
                self.request = self.make_state(checkpoint, self.kernel, self.rank, self.device, weights)
                torch.npu.synchronize()
        except BaseException:
            self.close()
            raise

    def start(self, limit):
        if type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError("Expected a generation limit of 1 to 64 tokens")
        if self.limit is not None or self.request.active:
            raise RuntimeError("A V4.1 request is already active")
        self.limit = limit
        self.delivered = 1
        self._step_pending = False
        self.accepted = []

    def _verify_model(self):
        if self.runner.get_model().language_model is not self.language_model:
            raise RuntimeError("The native model changed. Recreate the worker before decoding.")
        for binding in self.bindings.values():
            binding.verify()

    def verify(self):
        self._verify_model()
        self.kernel.native_w13.verify()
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

    def _verify_active(self):
        if not self.request.active or self.limit is None:
            raise RuntimeError("Cannot decode before native prefill")
        if self.capture:
            self.verify()
        else:
            # The eager binding checks W13 owners and every request view in the same vote.
            self._verify_model()

    def launch(self):
        if not self.capture:
            with torch.inference_mode():
                if self.eager is None:
                    # Compare against the original allocation before adopting a fixed frame.
                    with rank_local_stage(self.group, "verify V4.1 eager buffers"):
                        self._verify_active()
                        self.request.verify()
                    self.eager = self.kernel.prepare_eager(self.request.values)
                with self.eager.stage("launch V4.1 decode"):
                    self.eager.submit(self.request.values, verify=self._verify_active)
            return
        with rank_local_stage(self.group, "verify V4.1 replay owners"):
            self._verify_active()
        self.record()
        with rank_local_stage(self.group, "launch V4.1 decode"), torch.inference_mode():
            self.graph.replay()

    def receive(self, group, payload, generation):
        dist.broadcast(payload, src=self.leader, group=group)
        count, *tokens = payload.tolist()
        ids = accepted_tokens(count, tokens)
        if generation != self.request.generation or not self.request.active:
            raise RuntimeError("Stale V4.1 decode result")
        self.accepted.append(count)
        result = ids[:self.limit - self.delivered]
        self.delivered += len(result)
        return result

    def step(self):
        if self.limit is None:
            raise RuntimeError("No active V4.1 request")
        if self._step_pending:
            raise RuntimeError("Previous decode result is missing. Call finish() to retire the request.")
        if self.delivered >= self.limit:
            return []
        # The graph can advance the anchor before readback or broadcast fails.
        # Keep this request blocked until delivery succeeds or it is retired.
        self._step_pending = True
        self.launch()
        with rank_local_stage(self.group, "read V4.1 accepted tokens"):
            torch.npu.synchronize()
            payload = torch.empty(ROWS + 1, dtype=torch.int32, device="cpu")
            if self.rank == 0:
                payload[0].copy_(self.request.values["accepted_counts"][0])
                payload[1:].copy_(self.request.values["accepted_ids"][0, :ROWS])
        result = self.receive(self.group, payload, self.request.generation)
        self._step_pending = False
        return result

    def finish(self):
        if self.limit is None:
            raise RuntimeError("No V4.1 request to retire")
        used = self.request.active
        if used:
            self.request.finish(self.request.generation)
        self.limit = None
        return {
            "rank": self.rank, "generation": self.request.generation, "accepted_counts": self.accepted,
            "reencoded_groups": self.request.reencoded if used else 0,
        }

    def close(self):
        if self.runtime is not None:
            torch.npu.synchronize()
            if self.graph is not None:
                self.graph.reset()
                self.graph = None
            if self.eager is not None:
                self.runtime.drain()
                self.eager.close()
            self.runtime.close()
            self.runtime = None
        self.eager = None
        self.request = self.kernel = self.language_model = self.runner = None
        self.bindings.clear()
        if self.scratch is not None:
            self.scratch.cleanup()
            self.scratch = None


def _check_decode_step(values, expected):
    """Compare only the live request and the draft rows published for its next step."""
    count = int(values["accepted_counts"][0].item())
    ids = expected["accepted_ids"]
    if ids.ndim != 1 or count != ids.numel() or not 1 <= count <= ROWS:
        raise AssertionError("Unexpected accepted length")
    torch.testing.assert_close(values["accepted_ids"][0, :count].cpu(), ids)
    for name in ("target_hidden_padded", "sample_logits_buf"):
        actual = values[name][:ROWS].cpu()
        if not torch.isfinite(actual).all():
            raise AssertionError(f"Non-finite {name}")
        torch.testing.assert_close(actual, expected[name], rtol=0, atol=0)

    slots = values["context_slots"][:, :count].cpu()
    torch.testing.assert_close(slots, expected["context_slots"])
    cache = values["draft_window_cache"]
    rows = cache.view(cache.shape[0], -1, cache.shape[-1])
    if (slots < 0).any() or (slots >= rows.shape[1]).any():
        raise AssertionError("Missing or invalid draft cache slot")
    published = torch.stack([
        layer.index_select(0, indices.to(layer.device)).cpu()
        for layer, indices in zip(rows, slots, strict=True)
    ])
    torch.testing.assert_close(published, expected["draft_kv"])


def validate_two_steps(worker, reference):
    """Run two consecutive full-graph calls on an initialized EP8 handoff."""
    with rank_local_stage(worker.group, "check two-step validation inputs"):
        if not worker.request.active or worker.accepted or worker.limit - worker.delivered < 2 * ROWS:
            raise ValueError("Expected a fresh handoff with room for two complete steps")
        if worker.rank == 0 and len(reference) != 2:
            raise ValueError("Expected two independent reference steps")
    for step in range(2):
        worker.step()
        with rank_local_stage(worker.group, f"compare PD6 decode step {step}"):
            if worker.rank == 0:
                _check_decode_step(worker.request.values, reference[step])
