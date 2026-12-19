# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Keep native vLLM prefill and dispatch Lib decode through public PyPTO."""

import hashlib
import os
import re
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import pypto
import pypto.torch
from pypto.jit._persistent import JITArtifactStore
from decode_fwd import configure_layer_graph, decode_logits
from compile_decode import RUNTIMES, decode_samples
from kernel_io import ReplayCounter, stage_inputs, validate_active_batch
from capture_inputs import CaptureInputs, EagerInputs, PinnedCopies
from capture_overlap import replay_barrier_required
from models.qwen3_14b.contract import get_qwen3_14b_contract
from qwen_model import (
    BATCH,
    HEAD_DIM,
    HEADS,
    LAYERS,
    MAX_SEQ_LEN,
    PAGE,
    allocate_layer_caches,
    normalize_library_path,
    pack_model_weights,
    rope_tables,
    validate_config,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.workspace import init_workspace_manager
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm.forward_context import get_forward_context
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
from vllm_ascend.worker.worker import NPUWorker

TABLE_STRIDE = MAX_SEQ_LEN // PAGE
# The fused B16 Qwen decode needs about 291 MiB of HBG scratch.
HBG_HEAP_BYTES = 384 * 1024 * 1024


class KernelDecode:
    def __init__(self, runtime, weights, caches, device, model_config, *, eager_timing=False):
        self.device = device
        self.eager_timing = eager_timing
        configure_layer_graph(runtime == "hbg")
        self.page_count = caches[0].shape[1]
        self.closed = False
        self.audited_steps = 0
        self.audited_address_ranges = 0
        self.caches = caches
        self.values = {
            **weights,
            "k_cache": caches[0].view(-1, HEAD_DIM),
            "v_cache": caches[1].view(-1, HEAD_DIM),
        }
        specs = get_qwen3_14b_contract().kernels["decode_logits"].args
        samples = decode_samples(model_config, self.page_count)
        for spec, sample in zip(specs, samples, strict=True):
            name = spec.name
            if name not in self.values:
                self.values[name] = torch.zeros(sample.shape, dtype=sample.dtype, device=device)
            value = self.values[name]
            if value.shape != sample.shape or value.dtype != sample.dtype or not value.is_contiguous():
                raise ValueError(f"tensor differs from the Lib decode ABI: {name}")
        self.args = tuple(self.values[spec.name] for spec in specs)
        pypto.torch.init(
            device=device.index,
            platform="a2a3",
            runtime=RUNTIMES[runtime],
            ring_heap=HBG_HEAP_BYTES if runtime == "hbg" else None,
        )

    def __call__(self, input_ids, metadata, policy=None):
        table = self.stage(input_ids, metadata)
        if policy is not None:
            policy.stage_complete()
        # Reading device metadata back to the host serializes adjacent submissions.
        if not self.eager_timing:
            self.check_kv(table)
        return self.submit()

    def warm_capture(self):
        # The cache is empty at startup. Give each row one valid page, then
        # clear the token locations touched by the eager warmup before prefill.
        pages = torch.arange(1, BATCH + 1, device=self.device, dtype=torch.int32)
        self.values["sampled_ids_in"].zero_()
        self.values["seq_lens"].fill_(1)
        table = self.values["block_table"].view(BATCH, TABLE_STRIDE)
        table.fill_(-1)
        table[:, 0].copy_(pages)
        self.values["slot_mapping"].copy_(pages * PAGE)
        self.submit()
        torch.npu.synchronize(self.device)
        for cache in self.caches:
            cache[:, 1 : BATCH + 1, 0].zero_()
        torch.npu.synchronize(self.device)

    def stage(self, input_ids, metadata):
        return stage_inputs(self.values, input_ids, metadata)

    def submit(self):
        build_error = RuntimeError("Stock-PyPTO validation requires the off-device cache entry")
        # Preserve stock execution and fail immediately if the test would compile on-card.
        with (
            patch.object(decode_logits, "_compile", side_effect=build_error),
            patch.object(JITArtifactStore, "get_or_build", side_effect=build_error),
        ):
            decode_logits(*self.args)
        return self.values["out"]

    def check_kv(self, table):
        pages_in_use = set()
        lengths = self.values["seq_lens"].tolist()
        slots = self.values["slot_mapping"].tolist()
        for row, length, slot in zip(table.tolist(), lengths, slots, strict=True):
            page, offset = divmod(length - 1, PAGE)
            pages = row[: page + 1]
            if (
                length < 1
                or len(pages) != page + 1
                or any(not 0 <= p < self.page_count for p in pages)
                or len(set(pages)) != len(pages)
                or pages_in_use.intersection(pages)
                or slot != pages[-1] * PAGE + offset
            ):
                raise RuntimeError("invalid or overlapping KV pages in the decode batch")
            pages_in_use.update(pages)

        ranges = []
        for cache in self.caches:
            base = cache.data_ptr()
            layer_bytes = cache.stride(0) * cache.element_size()
            page_bytes = cache.stride(1) * cache.element_size()
            for layer in range(cache.shape[0]):
                for page in pages_in_use:
                    start = base + layer * layer_bytes + page * page_bytes
                    ranges.append((start, start + page_bytes))
        ranges.sort()
        if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
            raise RuntimeError("overlapping K/V device address ranges in the decode batch")
        self.audited_steps += 1
        self.audited_address_ranges += len(ranges)

    def close(self):
        if not self.closed:
            torch.npu.synchronize(self.device)
            self.closed = True


class KernelModel(Qwen3ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.kernel = None
        self.eager_inputs = None
        self.kernel_caches = None
        self.kernel_logits = False
        self.kernel_steps = 0

    def initialize_packed_weights(self, device):
        self.kernel_weights = pack_model_weights(self)
        cos, sin = rope_tables(Path(self.vllm_config.model_config.model))
        self.kernel_weights.update(rope_cos=cos.to(device), rope_sin=sin.to(device))
        torch.npu.synchronize(device)
        torch.npu.empty_cache()

    def prepare_kernel(self, device):
        config = self.vllm_config.additional_config["kernel"]
        normalize_library_path()
        pypto.configure_cache(
            pypto.CacheConfig(enabled=True, root=Path(config["cache"]), readonly=True)
        )
        self.kernel = KernelDecode(
            config["runtime"],
            self.kernel_weights,
            self.kernel_caches,
            device,
            self.vllm_config.model_config.hf_config,
            eager_timing=config.get("eager_timing", False),
        )

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        metadata = get_forward_context().attn_metadata
        entry = next(iter(metadata.values())) if metadata else None
        self.kernel_logits = False
        if entry is None or entry.num_prefills:
            if entry is not None and entry.num_decodes:
                raise ValueError("expected separate prefill and decode batches")
            result = Qwen3ForCausalLM.forward(self, input_ids, positions, intermediate_tensors, inputs_embeds)
            if self.eager_inputs is not None:
                self.eager_inputs.native_complete()
            return result
        if self.kernel is None:
            self.prepare_kernel(input_ids.device)
        logits = self.kernel(input_ids, entry, self.eager_inputs)
        self.kernel_steps += 1
        self.kernel_logits = True
        return logits

    def compute_logits(self, hidden_states):
        if self.kernel_logits:
            self.kernel_logits = False
            return hidden_states[:, : self.config.vocab_size].contiguous()
        return super().compute_logits(hidden_states)


class KernelRunner(NPUModelRunner):
    model_type = KernelModel
    native_prefills = 0

    def execute_model(self, scheduler_output, *args, **kwargs):
        policy = getattr(self, "capture_input_policy", None)
        if policy is None:
            return super().execute_model(scheduler_output, *args, **kwargs)
        try:
            active = policy.begin(scheduler_output)
            with PinnedCopies(policy) if active else nullcontext():
                result = super().execute_model(scheduler_output, *args, **kwargs)
            policy.finish()
            return result
        except BaseException as primary:
            try:
                policy.abort()
            except BaseException as cleanup:
                raise primary from cleanup
            raise

    def _prepare_inputs(self, *args, **kwargs):
        policy = getattr(self, "capture_input_policy", None)
        native = super()._prepare_inputs
        return native(*args, **kwargs) if policy is None else policy.prepare(native, *args, **kwargs)

    def _prepare_input_ids(self, *args, **kwargs):
        policy = getattr(self, "capture_input_policy", None)
        if policy is None:
            return super()._prepare_input_ids(*args, **kwargs)
        with policy.input_ids_context():
            return super()._prepare_input_ids(*args, **kwargs)

    def _select_sample_hidden_states(self, hidden_states, logits_indices):
        policy = getattr(self, "capture_input_policy", None)
        if policy is None or policy.slot is None:
            return hidden_states[logits_indices]
        model = self.model.unwrap() if isinstance(self.model, ACLGraphWrapper) else self.model
        return policy.select(hidden_states, logits_indices, model.kernel.values["out"])

    def sample_tokens(self, *args, **kwargs):
        policy = getattr(self, "capture_input_policy", None)
        try:
            if policy is not None:
                policy.before_sampling()
            result = super().sample_tokens(*args, **kwargs)
        except BaseException as primary:
            try:
                if policy is not None:
                    policy.consumer_stream = torch.npu.current_stream(self.device)
                    policy.abort()
            except BaseException as cleanup:
                raise primary from cleanup
            raise
        if policy is not None:
            policy.sampled(result)
        return result

    def load_model(self):
        ModelRegistry.register_model("Qwen3ForCausalLM", self.model_type)
        NPUModelRunner.load_model(self)
        self.model.initialize_packed_weights(self.device)
        if self.vllm_config.additional_config["kernel"].get("eager_overlap", False):
            if not callable(getattr(NPUModelRunner, "_select_sample_hidden_states", None)):
                raise RuntimeError("eager overlap requires the Ascend input adapter")
            # The pinned Ascend adapter uses this hook for index production in both modes.
            self.capture_input_policy = EagerInputs(self)
            self.model.eager_inputs = self.capture_input_policy

    def _model_forward(self, *args, **kwargs):
        validate_active_batch(
            self.input_batch.num_reqs, batch=BATCH, async_scheduling=self.use_async_scheduling, capture=False,
        )
        if self.input_batch.num_reqs and not self.input_batch.sampling_metadata.all_greedy:
            raise ValueError("Kernel smoke requires greedy sampling")
        result = super()._model_forward(*args, **kwargs)
        metadata = get_forward_context().attn_metadata
        if self.input_batch.num_reqs and metadata:
            self.native_prefills += next(iter(metadata.values())).num_prefills
        return result

    def _allocate_kv_cache_tensors(self, kv_cache_config):
        def layer_index(name):
            match = re.search(r"\.layers\.(\d+)\.", name)
            if match is None:
                raise ValueError("KV layer name does not identify a Qwen layer")
            return int(match.group(1))

        specs = self._get_layer_kv_cache_specs(kv_cache_config)
        names = sorted(specs, key=layer_index)
        if [layer_index(name) for name in names] != list(range(LAYERS)):
            raise ValueError("Kernel smoke requires one attention cache per Qwen layer")
        for spec in specs.values():
            if (spec.block_size, spec.num_kv_heads, spec.head_size, spec.dtype) != (
                PAGE,
                HEADS,
                HEAD_DIM,
                torch.bfloat16,
            ):
                raise ValueError("KV specification differs from the BSND decode ABI")
        tensors = kv_cache_config.kv_cache_tensors
        if len(tensors) != LAYERS or any(len(item.shared_by) != 1 for item in tensors):
            raise ValueError("Kernel smoke requires independent per-layer KV allocations")
        if len({item.size for item in tensors}) != 1:
            raise ValueError("KV layers must have equal capacity")
        page_bytes = 2 * PAGE * HEADS * HEAD_DIM * 2
        if tensors[0].size % page_bytes:
            raise ValueError("KV allocation is not page aligned")
        caches = allocate_layer_caches(pages=tensors[0].size // page_bytes, device=self.device)
        self.model.kernel_caches = caches
        return {
            name: tuple(cache[index].view(torch.int8).flatten() for cache in caches)
            for index, name in enumerate(names)
        }


class KernelWorker(NPUWorker):
    runner_type = KernelRunner
    capture = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        validate_config(self.vllm_config, capture=self.capture)
        self.kernel_failed = False

    def init_device(self):
        self.local_rank = int(os.environ["TASK_DEVICE"])
        self.device = self._init_device()
        init_workspace_manager(self.device, 1)
        self.model_runner = self.runner_type(self.vllm_config, self.device)

    def _kernel_model(self):
        model = self.model_runner.model
        return model.unwrap() if isinstance(model, ACLGraphWrapper) else model

    @contextmanager
    def _execution(self):
        if self.kernel_failed:
            raise RuntimeError("failed Kernel worker cannot admit another invocation")
        try:
            yield
        except BaseException:
            self.kernel_failed = True
            raise

    def execute_model(self, *args, **kwargs):
        with self._execution():
            return super().execute_model(*args, **kwargs)

    def sample_tokens(self, *args, **kwargs):
        with self._execution():
            return super().sample_tokens(*args, **kwargs)

    def close_kernel(self):
        model = self._kernel_model()
        policy = getattr(self.model_runner, "capture_input_policy", None)
        if policy is not None:
            policy.close()
            self.model_runner.capture_input_policy = None
            model.eager_inputs = None
        if model is not None and model.kernel is not None:
            model.kernel.close()

    def shutdown(self):
        self.close_kernel()
        super().shutdown()

    def kernel_stats(self):
        model = self._kernel_model()
        backend = model.kernel
        helpers = Path(__file__).with_name("qwen_model.py")
        policy = getattr(self.model_runner, "capture_input_policy", None)
        return {
            ("capture_overlap" if self.capture else "eager_overlap"): None if policy is None else {
                **policy.counts, "slots": policy.ring.slot_count,
            },
            "steps": model.kernel_steps,
            "native_prefills": self.model_runner.native_prefills,
            "failed": self.kernel_failed,
            "eager_timing": backend.eager_timing,
            "capture_timing": self.vllm_config.additional_config["kernel"].get("capture_timing", False),
            "audited_steps": backend.audited_steps,
            "audited_address_ranges": backend.audited_address_ranges,
            "device_id": self.device.index,
            "model_sources": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (Path(__file__), helpers)
            },
        }


class CaptureModel(KernelModel):
    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if get_forward_context().capturing:
            self.recorded_calls += 1
            return self.kernel.submit()
        return Qwen3ForCausalLM.forward(self, input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states):
        if self.kernel is not None and hidden_states.shape[-1] == self.kernel.values["out"].shape[-1]:
            return hidden_states[:, : self.config.vocab_size].contiguous()
        return Qwen3ForCausalLM.compute_logits(self, hidden_states)


class CaptureRunner(KernelRunner):
    model_type = CaptureModel
    replays = 0
    record_only_verified = False

    def _native_replay_barrier_required(self):
        from vllm_ascend.compilation import acl_graph

        params = acl_graph._graph_params
        policy = getattr(self, "capture_input_policy", None)
        overlap_eligible = False
        if policy is not None and policy.slot is not None:
            from capture_inputs import permits_borrowed_logits

            overlap_eligible = (
                policy.borrow_allowed
                and permits_borrowed_logits(self.input_batch.sampling_metadata)
            )
        return replay_barrier_required(
            policy is not None and policy.slot is not None,
            overlap_eligible,
            self.record_only_verified,
            self.model.unwrap().kernel.closed,
            params,
        )

    def capture_model(self):
        wrapper = self.model
        if self.record_only_verified:
            raise RuntimeError("close the existing capture before recording again")
        if not isinstance(wrapper, ACLGraphWrapper):
            raise RuntimeError("expected vLLM-Ascend's ACLGraphWrapper")
        model = wrapper.unwrap()
        model.kernel_caches = wrapper.kernel_caches
        model.prepare_kernel(self.device)
        model.kernel.warm_capture()
        model.recorded_calls = 0
        model.kernel.values["out"].fill_(-999)
        torch.npu.synchronize(self.device)
        consumed = super().capture_model()
        torch.npu.synchronize(self.device)
        if model.recorded_calls != 1 or len(wrapper.concrete_aclgraph_entries) != 1:
            raise RuntimeError("expected exactly one recorded B16 decode graph")
        if not torch.all(model.kernel.values["out"] == -999).item():
            raise RuntimeError("recording executed decode")
        for entry in wrapper.concrete_aclgraph_entries.values():
            entry._replay_counter = ReplayCounter(entry.aclgraph)
        self.record_only_verified = True
        config = self.vllm_config.additional_config["kernel"]
        if config.get("capture_overlap", False):
            if not self.use_async_scheduling:
                raise ValueError("capture overlap requires async scheduling")
            if ("replay_barrier_required" not in vars(wrapper)
                    or not callable(getattr(NPUModelRunner, "_select_sample_hidden_states", None))):
                raise RuntimeError("capture overlap requires the explicit Ascend input/replay adapter")
            self.capture_input_policy = CaptureInputs(self)
            wrapper.replay_barrier_required = self._native_replay_barrier_required
        return consumed

    def _model_forward(self, num_tokens_padded, input_ids=None, *args, **kwargs):
        context = get_forward_context()
        policy = getattr(self, "capture_input_policy", None)
        if context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            result = super()._model_forward(num_tokens_padded, input_ids, *args, **kwargs)
            if policy is not None:
                policy.native_complete()
            return result
        model = self.model.unwrap()
        validate_active_batch(
            self.input_batch.num_reqs, batch=BATCH, async_scheduling=self.use_async_scheduling, capture=True,
        )
        metadata = next(iter(context.attn_metadata.values()))
        table = model.kernel.stage(input_ids, metadata)
        if policy is not None:
            policy.stage_complete()
        if not self.input_batch.num_reqs:
            return super()._model_forward(num_tokens_padded, input_ids, *args, **kwargs)
        if not self.record_only_verified or metadata.num_prefills or num_tokens_padded != BATCH:
            raise RuntimeError("expected a recorded graph for a full B16 decode step")
        if not self.vllm_config.additional_config["kernel"].get("capture_timing", False):
            model.kernel.check_kv(table)
        entry = self.model.concrete_aclgraph_entries[context.batch_descriptor]
        counter = entry._replay_counter
        counter.check(entry.aclgraph)
        before = counter.calls
        failures = counter.failures
        result = super()._model_forward(num_tokens_padded, input_ids, *args, **kwargs)
        counter.check_submission(entry.aclgraph, before, failures)
        self.replays += 1
        model.kernel_steps += 1
        return result

    def _update_full_graph_params_if_needed(self, forward_context, num_tokens_padded, positions):
        # The Lib graph reads its own staged metadata and has no native attention graph parameters.
        if forward_context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            super()._update_full_graph_params_if_needed(forward_context, num_tokens_padded, positions)


class CaptureWorker(KernelWorker):
    runner_type = CaptureRunner
    capture = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
            raise ValueError("expected vLLM full decode graphs")

    def kernel_stats(self):
        return {
            **super().kernel_stats(),
            "captures": len(self.model_runner.model.concrete_aclgraph_entries),
            "replays": self.model_runner.replays,
            "record_only_verified": self.model_runner.record_only_verified,
        }

    def close_kernel(self):
        wrapper = self.model_runner.model
        if not isinstance(wrapper, ACLGraphWrapper):
            return super().close_kernel()
        backend = wrapper.unwrap().kernel
        if backend is None or backend.closed:
            return None
        policy = getattr(self.model_runner, "capture_input_policy", None)
        if policy is not None:
            policy.close()
            self.model_runner.capture_input_policy = None
            wrapper.replay_barrier_required = None
        torch.npu.synchronize(self.device)
        for entry in wrapper.concrete_aclgraph_entries.values():
            counter = getattr(entry, "_replay_counter", None)
            if counter is not None:
                counter.close()
                del entry._replay_counter
            if entry.aclgraph is not None:
                entry.aclgraph.reset()
        wrapper.concrete_aclgraph_entries.clear()
        self.model_runner.record_only_verified = False
        # The post-reset call reuses the final staged inputs. Audit them outside the timed interval.
        if (self.vllm_config.additional_config["kernel"].get("capture_timing", False)
                and self.model_runner.replays and not self.kernel_failed):
            try:
                backend.check_kv(backend.values["block_table"].view(BATCH, TABLE_STRIDE))
            except BaseException as primary:
                self.kernel_failed = True
                try:
                    super().close_kernel()
                except BaseException as cleanup:
                    raise primary from cleanup
                raise
        # An ordinary call retires the destroyed model before enqueueing.
        reentered = backend.audited_steps > 0 and not self.kernel_failed
        if reentered:
            backend.submit()
        super().close_kernel()
        if torch.ones(1, device=self.device).add_(1).item() != 2:
            raise RuntimeError("Torch device is unusable after graph teardown")
        return {"graph_reset": True, "pypto_reentered": reentered, "torch_usable": True}
