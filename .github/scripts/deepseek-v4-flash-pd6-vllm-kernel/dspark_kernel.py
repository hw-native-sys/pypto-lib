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
from collections.abc import Callable, Mapping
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
from pypto.runtime.shmem_gloo import acquire_gloo_shmem_window, require_shmem_window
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
    if native_w13_sha256 is None:
        from config import NATIVE_DECODE  # noqa: PLC0415

        platform = "a2a3"
        request = asdict(NATIVE_DECODE)
    else:
        # The native and banked V4.1 graphs have the same request geometry.
        # Require a separate pin for the graph that consumes address tables.
        if phase != "decode":
            raise ValueError("Native W13 is available only for A5 decode")
        from pd6_geometry import serving_geometry

        width, batch = serving_geometry()
        platform = "a5"
        request = {
            "model": "DeepseekV41ForCausalLM", "ranks": V41NativeW13.RANKS,
            "cp_size": 1, "lm_head_tp_size": 1, "decode_batch": batch, "draft_tokens": width,
            "engram_table_rows": [], "packed_routed_weights": False,
        }
    pointer = json.loads((directory / "kernel.json").read_text())
    if not isinstance(pointer, dict) or pointer.get("request") != request:
        hint = "rerun prepare.py" if platform == "a2a3" else "check the native W13 graph"
        raise ValueError(f"Incompatible DSpark request layout in {directory}; {hint}")
    # Only the original A2/A3 pointers omitted the target.
    if pointer.get("platform", "a2a3") != platform:
        raise ValueError(f"Expected DSpark platform {platform} in {directory}")
    if native_w13_sha256 is not None and (
        pointer.get("draft_write_start_column") != 9 or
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
    from pd6_geometry import serving_geometry

    width, batch = serving_geometry()
    # The manifest digest does not cover the request in kernel.json.
    for name, shape in (("accepted_ids", (batch, width + 1)), ("accepted_counts", (batch,))):
        param = params.get(name)
        if (
            param is None or param.direction != ParamDirection.Out or param.is_distributed or name in distributed
            or param.shape != shape or _to_torch_dtype(param.dtype) != torch.int32
        ):
            raise ValueError(f"Expected PD6 K={width} output {name} with shape {shape}")
    for name in ("routed_w1", "routed_w2", "routed_w3"):
        param = params.get(name)
        if (
            param is None or param.direction != ParamDirection.In or param.is_distributed or name in distributed
            or param.shape != V41NativeW13.TABLE_SHAPE or param.layout != "ND"
            or _to_torch_dtype(param.dtype) != torch.uint8
        ):
            raise ValueError(f"Expected a native W13 descriptor for {name}")


@contextmanager
def rank_local_stage(group, name, *, status=None, agreement=None):
    """Agree on local preparation errors before any rank enters the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    # Exchange text only. Handoff tensors and NPU exceptions stay local to the worker.
    with torch.inference_mode(False):
        if agreement is not None:
            if not agreement.agree(error is not None):
                return
        elif status is not None:
            status.fill_(int(error is not None))
            dist.all_reduce(status, op=dist.ReduceOp.MAX, group=group)
            if not status.item():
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

    def prepare_eager(self, values: Mapping[str, torch.Tensor | int]) -> "EagerDecode":
        """Bind fixed A5 buffers on all ranks, outside graph recording."""
        binding = None
        try:
            with rank_local_stage(self.group, "bind eager DSpark decode"):
                if self.config.platform != "a5" or self.artifact.runtime_name != "host_build_graph":
                    raise ValueError("Fixed eager decode requires A5 HBG")
                if str(dist.get_backend(self.group)) != "gloo":
                    raise ValueError("Fixed eager decode requires a CPU Gloo group")
                frame = self._prepare(values)
                if launch.check_frame(frame, self.config):
                    raise ValueError("Cannot prepare eager decode during graph capture")
                binding = EagerDecode(self, values, frame)
            # A collective factory must run after every rank has finished local setup.
            with torch.inference_mode(False):
                binding.connect()
            return binding
        except BaseException:
            if binding is not None:
                binding.close()
            raise

    def submit(self, values: Mapping[str, torch.Tensor | int]) -> None:
        """Agree before eager launch. Capture callers must agree before replay."""
        if torch.npu.is_current_stream_capturing():
            # The frame binds the recording stream. The caller surrounds the
            # whole recording with rank_local_stage so Gloo runs outside it.
            frame = self._prepare(values)
        else:
            with rank_local_stage(self.group, "prepare DSpark submission"):
                frame = self._prepare(values)
                launch.check_frame(frame, self.config)
        launch.invoke(self.artifact, frame, self.config)


class EagerDecode:
    """A serial decode binding. Only the contents of the tensors may change."""

    def __init__(self, kernel: DSparkRankKernel, values, frame: CallFrame) -> None:
        import torch_npu  # noqa: PLC0415
        from pypto import _torch_npu  # noqa: PLC0415

        self.kernel = kernel
        self.group = kernel.group
        self.config = kernel.config
        self.artifact = kernel.artifact
        self.native_w13 = kernel.native_w13
        self.parameters = kernel.parameters
        self.frame = frame
        self.inputs = dict(values)
        self.bound = dict(kernel._bound)
        self.get_format = torch_npu.get_npu_format
        self.storage_shape = _torch_npu.storage_shape
        self.views = []
        for arg in frame.tensors:
            tensor = arg.tensor
            window = getattr(tensor, "_pypto_shmem_window", None)
            context = window.device_ctx_ptr if window is not None else None
            physical = tuple(self.storage_shape(tensor)) if arg.metadata.format == 29 else None
            self.views.append((arg, tensor.dtype, tensor.device, window, context, physical))
        with torch.inference_mode(False):
            self.status = torch.empty(1, dtype=torch.int32, device="cpu")
        self.closed = False
        # Runtime support for retaining device-only sources is optional.
        # The regular invoke path still creates per-call diagnostic resources.
        bind = getattr(launch, "bind_eager", None)
        self.submission = self.view_guard = self.window_guard = self.agreement = None
        if bind is not None and not self.config.any_dfx_enabled():
            guard = getattr(launch, "bind_eager_views", None)
            if guard is not None:
                ordinary = tuple(arg.tensor for arg, _, _, window, _, _ in self.views if window is None)
                if ordinary:
                    self.view_guard = guard(ordinary)
                    if not callable(self.view_guard):
                        raise TypeError("Expected a tensor validation callback")
                    self.views = [view for view in self.views if view[3] is not None]
            check_window = getattr(launch, "bind_eager_window", None)
            if check_window is not None and self.views and all(view[3] is not None for view in self.views):
                self.window_guard = check_window(tuple(view[0] for view in self.views))
                if self.window_guard is not None:
                    if not callable(self.window_guard):
                        raise TypeError("Expected a SHMEM validation callback")
                    self.views = []
            self.submission = bind(self.artifact, frame, self.config)

    def connect(self) -> None:
        """Negotiate the same optional, host-only status transport on all ranks."""
        factory = getattr(launch, "bind_eager_status", None)
        enabled = self.submission is not None and callable(factory)
        peers = [None] * dist.get_world_size(self.group)
        dist.all_gather_object(peers, enabled, group=self.group)
        if all(peers):
            with rank_local_stage(self.group, "bind eager status channel"):
                self.agreement = factory(self.group)
                if self.agreement is not None and not (
                    callable(getattr(self.agreement, "agree", None)) and callable(getattr(self.agreement, "close", None))
                ):
                    self.agreement = None
                    raise TypeError("Invalid eager status channel")
            dist.all_gather_object(peers, self.agreement is not None, group=self.group)
            if any(peers) and not all(peers):
                raise RuntimeError("Inconsistent eager status channels across ranks")

    def stage(self, name: str):
        """Coordinate one local check or submission on the worker's CPU channel."""
        return rank_local_stage(self.group, name, status=self.status, agreement=self.agreement)

    def _verify(self, values) -> None:
        kernel, frame = self.kernel, self.frame
        if (
            self.closed or kernel.group is not self.group or kernel.config is not self.config
            or kernel.artifact is not self.artifact or kernel.parameters is not self.parameters
            or kernel.native_w13 is not self.native_w13
        ):
            raise RuntimeError("Eager decode kernel changed")
        if (
            torch.npu.current_device() != frame.device_index
            or torch.npu.current_stream(frame.device_index).stream_id != frame.stream.stream_id
            or launch.check_eager_call(self.config)
        ):
            raise RuntimeError("Eager decode requires the original device and stream outside capture")
        for current, saved in ((values, self.inputs), (kernel._bound, self.bound)):
            if current.keys() != saved.keys() or any(current[key] is not value for key, value in saved.items()):
                raise ValueError("Eager decode argument changed")
        if self.native_w13 is not None:
            self.native_w13.verify()
        if self.view_guard is not None:
            self.view_guard()
        if self.window_guard is not None:
            self.window_guard()
        for arg, dtype, device, window, context, physical in self.views:
            tensor, meta = arg.tensor, arg.metadata
            storage = tensor.untyped_storage()
            if (
                tensor.dtype != dtype or tensor.device != device or tensor.layout != torch.strided
                or tensor.shape != meta.shape or tensor.stride() != meta.strides
                or tensor.storage_offset() != meta.storage_offset or not tensor.is_contiguous()
                or tensor.is_conj() or tensor.is_neg() or (tensor.requires_grad and torch.is_grad_enabled())
                or tensor.data_ptr() != meta.data_ptr or storage is not arg.storage
                or storage.data_ptr() != meta.storage_ptr or storage.nbytes() != meta.storage_nbytes
            ):
                raise ValueError(f"Eager decode storage or view changed for {meta.name}")
            if getattr(tensor, "_pypto_shmem_window", None) is not window:
                raise ValueError(f"Eager decode mapping changed for {meta.name}")
            if window is not None:
                # Raw SHMEM views have no NPU storage descriptor.
                live = require_shmem_window(tensor, meta.name, meta.device_index)
                if live is not window or live.device_ctx_ptr != context:
                    raise ValueError(f"Eager decode SHMEM context changed for {meta.name}")
            elif self.get_format(tensor) != meta.format or (
                physical is not None and tuple(self.storage_shape(tensor)) != physical
            ):
                raise ValueError(f"Eager decode format changed for {meta.name}")

    def submit(self, values: Mapping[str, torch.Tensor | int], *, verify: Callable[[], None] | None = None) -> None:
        """Check owners collectively, then request a fresh ordinary KERNEL submission."""
        with self.stage("prepare eager DSpark decode"):
            if verify is not None:
                verify()
            self._verify(values)
        if self.submission is None:
            launch.invoke(self.artifact, self.frame, self.config)
        else:
            self.submission.submit()

    def close(self) -> None:
        """Retire the optional device-source lease before shutting down the worker."""
        if not self.closed:
            if self.submission is not None:
                self.submission.close()
            if self.agreement is not None:
                self.agreement.close()
                self.agreement = None
            self.view_guard = None
            self.window_guard = None
            self.closed = True
