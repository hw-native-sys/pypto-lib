# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Restore precompiled DSpark kernels and bind their worker-owned SHMEM windows."""

import hashlib
import json
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from dspark_weights import V41NativeW13
from golden.runner import _strip_ssa_suffix
from pypto._artifact_contract import ArtifactExecutionMode, ExecutionCapabilities
from pypto._identity import ToolchainIdentity
from pypto.ir.compiled_artifact import CompiledArtifact
from pypto.ir.param_info import _to_torch_dtype
from pypto.jit._artifact_manifest import ArtifactKey, ArtifactSpec, ArtifactState, BuildKind
from pypto.jit.artifact_cache import ArtifactStore
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime._artifact_runtime import restore_artifact
from pypto.runtime.kernel.context import get_process_kernel_state
from pypto.runtime.shmem_gloo import acquire_gloo_shmem_window
from pypto.torch import launch
from pypto.torch.interop import CallFrame, describe_kernel_call


def dspark_ring_heap(runtime: str) -> int | tuple[int, ...]:
    """The B1 HBG decode peaks at 5,972,926,464 bytes after MoE window retirement."""
    if runtime == "host_build_graph":
        return 6 << 30
    if runtime == "tensormap_and_ringbuffer":
        return tuple(size << 20 for size in (512, 1024, 1536, 1024))
    raise ValueError(f"Unsupported DSpark runtime: {runtime}")


def load_dspark_kernel(
    directory: Path, scratch: Path, phase: str, *, native_w13_sha256: str | None = None,
) -> CompiledArtifact:
    """Validate the selected binary-ready artifact before binding the worker."""
    pointer = json.loads((directory / "kernel.json").read_text())
    if isinstance(pointer, dict) and pointer.get("platform") == "a5":
        if pointer.get("routed_w13_layout") == "banked":
            raise ValueError("Banked V4.1 graphs are for reference only. Rebuild with --routed-w13-layout native_w13")
        if native_w13_sha256 is None and "routed_w13_layout" in pointer:
            raise ValueError("A5 native_w13 requires a pinned manifest digest")
    if native_w13_sha256 is None:
        from config import NATIVE_DECODE  # noqa: PLC0415

        platform = "a2a3"
        request = asdict(NATIVE_DECODE)
    else:
        # The native and banked V4.1 graphs have the same request geometry.
        # Require a separate pin for the graph that consumes address tables.
        if phase != "decode":
            raise ValueError("Native W13 is available only for A5 decode")
        platform = "a5"
        request = {
            "model": "DeepseekV41ForCausalLM", "ranks": V41NativeW13.RANKS,
            "cp_size": 1, "lm_head_tp_size": 1, "decode_batch": 16, "draft_tokens": 3,
            "engram_table_rows": [384006168, 384016682], "packed_routed_weights": False,
        }
    if not isinstance(pointer, dict) or pointer.get("request") != request:
        hint = "rerun prepare.py" if platform == "a2a3" else "check the native W13 graph"
        raise ValueError(f"Incompatible DSpark request layout in {directory}; {hint}")
    # Only the original A2/A3 pointers omitted the target.
    if pointer.get("platform", "a2a3") != platform:
        raise ValueError(f"Expected DSpark platform {platform} in {directory}")
    if native_w13_sha256 is not None and (
        pointer.get("runtime") != "host_build_graph" or pointer.get("sha256") != native_w13_sha256
    ):
        raise ValueError("Expected the pinned native W13 HBG graph")
    if pointer.get("phase") != phase:
        raise ValueError(f"Expected the DSpark {phase} artifact in {directory}")
    manifest = (directory / pointer["manifest"]).resolve()
    if not manifest.is_relative_to(directory.resolve()):
        raise ValueError("DSpark manifest lies outside its kernel directory")
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != pointer["sha256"]:
        raise ValueError(f"DSpark artifact manifest changed in {directory}")
    record = json.loads(data)
    components = record["components"]
    key = ArtifactKey(
        ToolchainIdentity(**components["environment"]),
        components["source"],
        components["specialization"],
        ArtifactExecutionMode.KERNEL,
    )
    spec = ArtifactSpec(
        ArtifactState.BINARY_READY,
        BuildKind.SINGLE_CHIP,
        tuple(record["required_files"]),
        ExecutionCapabilities.from_record(record["supported_execution_modes"]),
    )
    store = ArtifactStore(directory, readonly=True)
    hit = store.lookup(key, spec)
    if hit.handle is None:
        raise RuntimeError(f"Invalid DSpark artifact in {directory}: {hit.reason}")
    if manifest != (hit.handle.directory / "artifact_manifest.json").resolve():
        raise ValueError("DSpark pointer must name the canonical artifact manifest")
    scratch.mkdir(parents=True, exist_ok=True)
    artifact = restore_artifact(store, hit.handle, scratch, consumer=ArtifactExecutionMode.KERNEL)
    if artifact.platform != platform:
        raise ValueError(f"DSpark platform disagrees with the artifact in {directory}")
    if native_w13_sha256 is not None:
        _validate_native_w13(artifact)
    artifact.load()
    if artifact.runtime_name != pointer.get("runtime"):
        raise ValueError(f"DSpark runtime disagrees with the artifact in {directory}")
    return artifact


def _parameter_map(parameters):
    """Keep compiled order and make each public argument name unambiguous."""
    params = {_strip_ssa_suffix(p.name): p for p in parameters}
    if len(params) != len(parameters):
        raise ValueError("Duplicate compiled parameter names after SSA normalization")
    return params


def _validate_native_w13(artifact: CompiledArtifact) -> None:
    """Reject ordinary routed matrices before passing them any device addresses."""
    metadata = artifact.metadata
    if metadata is None or artifact.platform != "a5":
        raise ValueError("Expected A5 metadata for native W13")
    params = _parameter_map(metadata.parameters)
    distributed = {_strip_ssa_suffix(metadata.parameters[i].name) for _, i in metadata.comm_context_bindings or ()}
    for name in ("routed_w1", "routed_w3"):
        param = params.get(name)
        if (
            param is None or param.direction != ParamDirection.In or param.is_distributed or name in distributed
            or param.shape != V41NativeW13.TABLE_SHAPE or param.layout != "ND"
            or _to_torch_dtype(param.dtype) != torch.uint8
        ):
            raise ValueError(f"Expected a native W13 descriptor for {name}")


@contextmanager
def rank_local_stage(group, name):
    """Report local failures to all ranks before the next stage."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    # Keep the success path on CPU and exchange error text only on failure.
    with torch.inference_mode(False):
        failed = torch.tensor([int(error is not None)], dtype=torch.int32, device="cpu")
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
        if not failed.item():
            return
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
        templates[_strip_ssa_suffix(param.name)] = torch.empty(tuple(param.shape), dtype=dtype, device="meta")
    return templates


class DSparkRankKernel:
    """Keep symmetric buffers alive across decode steps in one initialized KERNEL worker."""

    def __init__(
        self, artifact: CompiledArtifact, group: dist.ProcessGroup, local_rank: int, *, language_model=None,
    ) -> None:
        with rank_local_stage(group, "register DSpark kernel"):
            self.group = group
            self.artifact = artifact
            templates = _communication_templates(artifact)
            metadata = artifact.metadata
            first_context = metadata.comm_context_bindings[0][0]
            self.info = _parameter_map(metadata.parameters[:first_context])
            state = get_process_kernel_state()
            self.config = state.require_config()
            self.native_w13 = None
            if artifact.platform == "a5":
                if artifact.runtime_name != "host_build_graph":
                    raise ValueError("Native W13 requires HBG")
                if language_model is None or dist.get_world_size(group) != V41NativeW13.RANKS:
                    raise ValueError("Native W13 requires an EP8 group and a live V4.1 model")
                _validate_native_w13(artifact)
                self.native_w13 = V41NativeW13(language_model, dist.get_rank(group), local_rank)
            elif language_model is not None:
                raise ValueError("Native W13 requires A5")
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
            self._bound = dict(self.slots)
            if self.native_w13 is not None:
                self._bound.update(self.native_w13.device_tables())
            # Remote writes may begin as soon as the first rank submits a step.
            torch.npu.current_stream(local_rank).synchronize()
            self.parameters = tuple(self.info)
            self.inputs = frozenset(self.parameters).difference(self._bound)

    def _prepare(self, values: Mapping[str, torch.Tensor | int]) -> CallFrame:
        if self.inputs != values.keys():
            raise ValueError(
                f"Invalid DSpark arguments: missing={sorted(self.inputs - values.keys())}, "
                f"unexpected={sorted(values.keys() - self.inputs)}"
            )
        if self.native_w13 is not None:
            self.native_w13.verify()
        bound = (self._bound[name] if name in self._bound else values[name] for name in self.parameters)
        metadata = self.artifact.metadata
        return describe_kernel_call(
            metadata.parameters,
            metadata.return_aliases,
            tuple(bound),
            platform=self.config.platform,
            device_index=self.config.device_id,
            distributed_indices=tuple(index for _, index in metadata.comm_context_bindings),
            append_contexts=True,
        )

    def _invoke(self, frame: CallFrame, values: Mapping[str, torch.Tensor | int]) -> None:
        if self.artifact.platform == "a5" and "attention_count" in values:
            # Match the two empty-prefix bits of the V4.1 PROGRAM schedule.
            outer_hash = 2 * (values["attention_count"] <= 0) + (values["local_moe_tokens"] <= 0)
            launch.invoke(self.artifact, frame, self.config, outer_calendar_hash=outer_hash)
        else:
            launch.invoke(self.artifact, frame, self.config)

    def submit(self, values: Mapping[str, torch.Tensor | int]) -> None:
        """Agree before and after eager launch. Capture callers coordinate outside recording."""
        if torch.npu.is_current_stream_capturing():
            # The frame binds the recording stream. The caller surrounds the
            # whole recording with rank_local_stage so Gloo runs outside it.
            frame = self._prepare(values)
            self._invoke(frame, values)
            return
        with rank_local_stage(self.group, "prepare DSpark submission"):
            frame = self._prepare(values)
            launch.check_frame(frame, self.config)
        with rank_local_stage(self.group, "launch DSpark kernel"):
            self._invoke(frame, values)
