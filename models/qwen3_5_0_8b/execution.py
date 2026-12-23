# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resident Torch buffers and upstream PyPTO JIT dispatch for one Qwen model."""
import torch
import torch_npu  # noqa: F401 - registers the NPU device with Torch.

import pypto.torch
from pypto._artifact_contract import ArtifactExecutionMode
from pypto.runtime import CompileOptions
from pypto.runtime.kernel.context import get_process_kernel_state
from pypto.torch import launch
from pypto.torch.interop import CallSignature


class Binding:
    """Fixed input and output storage for a single forward signature."""

    def __init__(self, inputs, logits, sampled, mode, device):
        sizes = [t.numel() for t in inputs]
        count = sum(sizes)
        self.host = torch.empty(count, dtype=torch.int32, pin_memory=True)
        self.device = torch.empty_like(self.host, device=device)
        self.host_views = tuple(v.view(t.shape) for v, t in zip(self.host.split(sizes), inputs, strict=True))
        self.inputs = tuple(v.view(t.shape) for v, t in zip(self.device.split(sizes), inputs, strict=True))
        self.logits = torch.empty_like(logits, device=device)
        self.sampled = torch.empty_like(sampled, device=device)
        output = sampled if mode == 2 else logits
        self.host_result = torch.empty_like(output, pin_memory=True) if mode else None
        self.graph = None

    def stage(self, inputs):
        for view, tensor in zip(self.host_views, inputs, strict=True):
            view.copy_(tensor)
        self.device.copy_(self.host, non_blocking=True)


class Execution:
    def __init__(self, device, heap_bytes):
        torch.npu.set_device(device)
        pypto.torch.init(device=device, runtime="host_build_graph", aicpu_thread_num=4, ring_heap=heap_bytes)
        self.device = torch.device("npu", device)
        self.stream = torch.npu.Stream(device=self.device)
        self.bindings = {}

        # The model's annotated dynamic axes cover all request shapes. Resolve
        # its immutable sources once, then use PyPTO's ordinary frame validation,
        # registration, stream ordering and resource ownership on every call.
        self.config = get_process_kernel_state().require_config()
        self.programs = {}

    def _resolve(self, kernel):
        artifact, _, _ = kernel._resolve_compiled(
            (), {"config": CompileOptions()}, allow_signature_mode=True,
            _contract=ArtifactExecutionMode.KERNEL, _kernel_config=self.config,
        )
        artifact.execution_capabilities.require(ArtifactExecutionMode.KERNEL)
        metadata = artifact.metadata
        signature = CallSignature(
            metadata.parameters, return_aliases=metadata.return_aliases, platform=self.config.platform,
        )
        return artifact, signature

    def prepare(self, kernel):
        """Compile and register once without submitting a step or touching request state."""
        if kernel not in self.programs:
            artifact, signature = self._resolve(kernel)
            get_process_kernel_state().ensure_callable(artifact, self.config)
            self.programs[kernel] = artifact, signature

    def _invoke(self, kernel, args):
        self.prepare(kernel)
        artifact, signature = self.programs[kernel]
        launch.check_eager_call(self.config)
        frame = signature.describe_call(args)
        launch.invoke(artifact, frame, self.config)

    def forward(
        self, kernel, inputs, page_size, mode, weights, caches, logits, sampled, slot, capture, extra_scalars,
    ):
        # Graph capture freezes scalars and storage addresses. The table and
        # row IDs are staged again on every call, even on a cache hit.
        signature = (kernel, len(inputs[0]), len(inputs[-1]), page_size, mode, extra_scalars)
        with torch.npu.stream(self.stream):
            cached = self.bindings.get(slot)
            if cached is None or cached[0] != signature:
                if cached is not None and cached[1].graph is not None:
                    cached[1].graph.reset()
                binding = Binding(inputs, logits, sampled, mode, self.device)
                self.bindings[slot] = signature, binding
                first = True
            else:
                binding = cached[1]
                first = False
            binding.stage(inputs)
            if not capture or binding.graph is None:
                ids, positions, owners, table, rows = binding.inputs
                args = (ids, positions, owners, table, page_size, mode, *extra_scalars, rows, *weights, *caches,
                        binding.logits, binding.sampled)
                if first or not capture:
                    # Execute a new shape once before capture. Never warm up on live cache state twice.
                    self._invoke(kernel, args)
                else:
                    binding.graph = torch.npu.NPUGraph()
                    with torch.npu.graph(binding.graph, stream=self.stream):
                        self._invoke(kernel, args)
            if capture and binding.graph is not None:
                binding.graph.replay()
            if mode:
                source = binding.sampled if mode == 2 else binding.logits
                binding.host_result.copy_(source, non_blocking=True)
            self.stream.synchronize()
            if mode:
                destination = sampled if mode == 2 else logits
                destination.copy_(binding.host_result)

    def close(self):
        self.stream.synchronize()
        for _, binding in self.bindings.values():
            if binding.graph is not None:
                binding.graph.reset()
        self.bindings.clear()
        get_process_kernel_state().drain()
