# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind rank-local DSpark KERNEL arguments to a vLLM worker's SHMEM window."""

from collections.abc import Mapping
from contextlib import contextmanager

import torch
import torch.distributed as dist
from pypto.ir.compiled_artifact import CompiledArtifact
from pypto.ir.param_info import _to_torch_dtype
from pypto.runtime.kernel.context import get_process_kernel_state
from pypto.runtime.shmem_gloo import acquire_gloo_shmem_window
from pypto.torch import launch
from pypto.torch.interop import describe_kernel_call


@contextmanager
def rank_local_stage(group, name):
    """Agree on local preparation errors before any rank enters the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    # Exchange text only. Handoff tensors and NPU exceptions stay local to the worker.
    with torch.inference_mode(False):
        errors = [None] * dist.get_world_size(group)
        message = f"{type(error).__name__}: {error}" if error is not None else None
        dist.all_gather_object(errors, message, group=group)
    for rank, message in enumerate(errors):
        if message is not None:
            raise RuntimeError(f"{name} failed on rank {rank}: {message}") from error


def _communication_templates(artifact: CompiledArtifact) -> dict[str, torch.Tensor]:
    """Validate all communication slot shapes and dtypes without allocating device memory."""
    metadata = artifact.metadata
    if metadata is None or metadata.return_aliases is None or not metadata.comm_context_bindings:
        raise ValueError("Missing explicit communication bindings")
    templates = {}
    for _, index in metadata.comm_context_bindings:
        param = metadata.parameters[index]
        dtype = _to_torch_dtype(param.dtype)
        if dtype is None:
            raise ValueError(f"Unsupported communication slot dtype: {param.name}: {param.dtype}")
        templates[param.name] = torch.empty(tuple(param.shape), dtype=dtype, device="meta")
    return templates


class DSparkRankKernel:
    """Keep symmetric buffers alive across decode steps in one initialized KERNEL worker."""

    def __init__(self, artifact: CompiledArtifact, group: dist.ProcessGroup, local_rank: int) -> None:
        with rank_local_stage(group, "register DSpark kernel"):
            self.artifact = artifact
            templates = _communication_templates(artifact)
            state = get_process_kernel_state()
            self.config = state.require_config()
            state.ensure_callable(artifact, self.config)
        self.window = acquire_gloo_shmem_window(
            rank=dist.get_rank(group),
            world_size=dist.get_world_size(group),
            device=f"npu:{local_rank}",
            slot_names=tuple(templates),
            slot_nbytes=tuple(t.nbytes for t in templates.values()),
            gloo_group=group,
        )
        with rank_local_stage(group, "bind DSpark communication slots"):
            self.slots = {
                name: self.window.as_torch_tensor(name, tuple(t.shape), t.dtype) for name, t in templates.items()
            }
            for slot in self.slots.values():
                slot.zero_()
            # Remote writes may begin as soon as the first rank submits a step.
            torch.npu.current_stream(local_rank).synchronize()
            metadata = artifact.metadata
            first_context = metadata.comm_context_bindings[0][0]
            self.info = {p.name: p for p in metadata.parameters[:first_context]}
            self.parameters = tuple(self.info)
            self.inputs = frozenset(self.parameters).difference(self.slots)

    def submit(self, values: Mapping[str, torch.Tensor | int]) -> None:
        """Enqueue one rank's step on the caller's current torch stream."""
        if self.inputs != values.keys():
            raise ValueError(
                f"Invalid DSpark arguments: missing={sorted(self.inputs - values.keys())}, "
                f"unexpected={sorted(values.keys() - self.inputs)}"
            )
        bound = (self.slots[name] if name in self.slots else values[name] for name in self.parameters)
        metadata = self.artifact.metadata
        frame = describe_kernel_call(
            metadata.parameters,
            metadata.return_aliases,
            tuple(bound),
            platform=self.config.platform,
            device_index=self.config.device_id,
            distributed_indices=tuple(index for _, index in metadata.comm_context_bindings),
            append_contexts=True,
        )
        launch.invoke(self.artifact, frame, self.config)
