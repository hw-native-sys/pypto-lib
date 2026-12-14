# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile PyPTO programs, run them on device, and validate against goldens.

Public entry point: :func:`run`.
"""

import ast
import fcntl
import hashlib
import inspect
import json
import math
import os
import re
import statistics
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

import torch

from .spec import ScalarSpec, TensorSpec
from .validation import validate_golden


@dataclass
class RunResult:
    """Result of a :func:`run` invocation."""

    passed: bool
    error: str | None = None
    execution_time: float | None = None
    work_dir: Path | None = None
    bench: Any = None  # BenchmarkStats when PYPTO_BENCH timed the run; None otherwise
    tensors: dict[str, torch.Tensor] | None = None  # host buffers when return_tensors=True

    def __str__(self) -> str:
        time_str = f" ({self.execution_time:.2f}s)" if self.execution_time is not None else ""
        if self.passed:
            return "PASS" + time_str
        msg = "FAIL"
        if self.error:
            msg += f": {self.error}"
        return msg + time_str


def _save_tensors(dest_dir: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Save a ``{name: tensor}`` dict as ``dest_dir/{name}.pt``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name, tensor in tensors.items():
        torch.save(tensor, dest_dir / f"{name}.pt")


# Off-card precision workflow.
#   PYPTO_DUMP_ACTUALS=<dir>   a replay writes its outputs there and skips validation
#   PYPTO_VALIDATE_DUMP=<dir>  compares such a dump against golden_data/out with the
#                              entry's real comparators, without compile or dispatch
_DUMP_ACTUALS_ENV = "PYPTO_DUMP_ACTUALS"
_VALIDATE_DUMP_ENV = "PYPTO_VALIDATE_DUMP"


def _load_tensors(src_dir: Path, subdir: str, names: list[str]) -> dict[str, torch.Tensor]:
    """Load ``src_dir/subdir/{name}.pt`` for each name."""
    return {n: torch.load(src_dir / subdir / f"{n}.pt", weights_only=True) for n in names}


def _required_files(spec: TensorSpec | ScalarSpec) -> list[tuple[str, str]]:
    """Return ``[(subdir, filename), ...]`` required for *spec* in a golden-data dir.

    - :class:`ScalarSpec`: ``in/{name}.pt`` (the 0-dim
      :attr:`ScalarSpec.value` tensor).
    - :class:`TensorSpec` pure input: ``in/{name}.pt``.
    - :class:`TensorSpec` pure output: ``out/{name}.pt``.
    - :class:`TensorSpec` inout: both ``in/{name}.pt`` and ``out/{name}.pt``.
    """
    if isinstance(spec, ScalarSpec):
        return [("in", f"{spec.name}.pt")]
    files: list[tuple[str, str]] = []
    if spec.is_input:
        files.append(("in", f"{spec.name}.pt"))
    if spec.is_output:
        files.append(("out", f"{spec.name}.pt"))
    return files


def _require_files(data_dir: Path, required: Iterable[tuple[str, str]]) -> None:
    """Raise ``ValueError`` listing every missing ``data_dir/{subdir}/{name}``."""
    missing = [
        str(data_dir / sub / name)
        for sub, name in required
        if not (data_dir / sub / name).is_file()
    ]
    if missing:
        raise ValueError(f"golden_data is missing files: {missing}")


def _reject_stepped(
    scalar_specs: Iterable[ScalarSpec],
    reason: str,
    *,
    only_specialized: bool = False,
) -> None:
    """Raise ``ValueError`` naming every stepped scalar in *scalar_specs*.

    *reason* is the caller's explanation; the offending names are appended to
    it. With *only_specialized*, a ``compile_runtime`` scalar is exempt: it
    survives specialization as a runtime parameter, so stepping it is legal.
    """
    stepped = sorted(
        spec.name for spec in scalar_specs
        if spec.has_benchmark_step and not (only_specialized and spec.compile_runtime)
    )
    if stepped:
        raise ValueError(f"{reason}; stepped scalars: {stepped}")


@contextmanager
def _log_level_scope(config: Any | None) -> Iterator[None]:
    """Restore the runtime log threshold after a run that overrode it.

    ``configure_log`` sets a process-global logger level, so a *config* carrying
    ``log_level`` would otherwise leak into every later :func:`run` in this
    process — including the calls that set no level of their own. That is the
    batched sweep the benchmarking guide asks for, and v9 is the ``[STRACE]``
    band, so the leak costs log volume on rounds meant to be timed.

    A no-op when *config* sets no ``log_level``: nothing was changed, so there
    is nothing to put back.
    """
    if not (isinstance(config, dict) and config.get("log_level") is not None):
        yield
        return
    from pypto.runtime.log_config import configure_log, current_level

    prior = current_level()
    try:
        yield
    finally:
        configure_log(prior)


class _Stage:
    """Context manager: print begin/done around a stage block."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._t0 = 0.0

    def __enter__(self) -> "_Stage":
        print(f"[RUN] {self._name} ...", flush=True)
        self._t0 = time.time()
        return self

    def __exit__(self, *_exc: Any) -> bool:
        dt = time.time() - self._t0
        print(f"[RUN] {self._name} done ({dt:.2f}s)", flush=True)
        return False


def normalize_config(config: Any | None) -> Any:
    """Build the one ``RunConfig`` that drives both phases.

    PyPTO reads the compile half off it via ``compile_kwargs()`` and the
    dispatch half via ``run_options()`` / ``dfx_options()``, and
    ``JITFunction.compile`` / ``CompiledProgram.__call__`` / ``benchmark`` all
    take the aggregate — so the harness translates once, here, and every phase
    reads the same object. There is no compile-vs-runtime split at the call
    site because there is no split downstream.

    *config* is a ``dict`` of ``RunConfig`` keyword arguments, a ready
    ``RunConfig``, or ``None``. ``log_level`` is the one key that is not a
    ``RunConfig`` field: it sets the PyPTO runtime log threshold and is applied
    here. Target fields also accept CLI strings and simulator booleans.
    Every other key goes straight to the constructor, so an unknown one
    is ``RunConfig``'s own ``TypeError`` naming it.
    """
    from pypto.runtime import RunConfig

    if not isinstance(config, dict):
        return config if config is not None else RunConfig()

    fields = dict(config)
    if isinstance(fields.get("backend_type"), str):
        from pypto.backend import BackendType

        backends = {"a2a3": BackendType.Ascend910, "a5": BackendType.Ascend950}
        backend = fields["backend_type"]
        if backend not in backends:
            raise ValueError(f"Invalid backend_type {backend!r}. Expected one of {sorted(backends)}.")
        fields["backend_type"] = backends[backend]
    if isinstance(fields.get("execution_mode"), bool):
        from pypto.runtime import ExecutionMode

        fields["execution_mode"] = ExecutionMode.SIM if fields["execution_mode"] else ExecutionMode.ONBOARD
    level = fields.pop("log_level", None)
    if level is not None:
        from pypto.runtime.log_config import configure_log
        configure_log(level)
    return RunConfig(**fields)


def _validate_stepped_swimlane(
    scalar_specs: Sequence[ScalarSpec], cfg: Any
) -> None:
    """Reject stepped scalars when one handle call launches multiple passes.

    An onboard swimlane capture runs the workload twice — a dep_gen pass for
    ``deps.json``, then a clean timing pass — and a stepped scalar cannot
    advance between two physical passes of one handle call. Both would carry
    dispatch 0's value and the swimlane would be silently wrong.
    """
    if not cfg.enable_chip_swimlane:
        return
    _reject_stepped(
        scalar_specs,
        "ScalarSpec benchmark_step is incompatible with enable_chip_swimlane; "
        "one handle call may launch multiple physical passes with the same "
        "scalar values",
    )


def _artifact_runtime(config_path: Path) -> str:
    """Read the baked ABI literal without executing generated Python."""
    try:
        for stmt in ast.parse(config_path.read_bytes(), filename=str(config_path)).body:
            if isinstance(stmt, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "RUNTIME_CONFIG" for target in stmt.targets
            ):
                config = ast.literal_eval(stmt.value)
                runtime = config.get("runtime") if isinstance(config, dict) else None
                return runtime if isinstance(runtime, str) and runtime else "unknown"
    except (OSError, SyntaxError, ValueError, TypeError):
        pass
    return "unknown"


def _report_a5_artifact_runtime(compiled: Any, work_dir: Path, cfg: Any) -> None:
    dc = cfg.distributed_config
    devices = list(dc.device_ids) if dc is not None else [cfg.device_id]
    next_levels = work_dir / "next_levels"
    if next_levels.is_dir():
        # These are chip callables. Multiple ranks can use the same callable.
        callables = {
            path.parent.name: _artifact_runtime(path)
            for path in sorted(next_levels.glob("*/kernel_config.py"))
        }
    else:
        cached = getattr(compiled, "_runtime_name", None)
        runtime = cached if isinstance(cached, str) and cached else _artifact_runtime(work_dir / "kernel_config.py")
        callables = {work_dir.name: runtime}
    print(f"[RUN] artifact runtime: devices={devices} callables={callables or 'unknown'}", flush=True)


def _stale_cpps(work_dir: Path, *, platform: str) -> list[Path]:
    """Find missing or outdated generated binaries using registered code identities.

    Generated kernels may have several registrations sharing one content-keyed
    binary. Require a fresh sidecar for every distinct code contract and the
    replay platform, using PyPTO's own identity function. Plain kernels and
    orchestration retain their legacy sibling naming. External, builtin and VPTO helper caches
    belong to the runtime.
    """
    stale: list[Path] = []
    # L3 artifacts contain one complete chip build per next_levels/{rank}.
    bases = [work_dir]
    next_levels = work_dir / "next_levels"
    if next_levels.is_dir():
        bases += [d for d in sorted(next_levels.iterdir()) if d.is_dir()]
    for base in bases:
        sidecars: dict[Path, set[tuple[Path, ...]]] = {}
        config_path = base / "kernel_config.py"
        if config_path.is_file():
            from pypto.runtime._artifact_sources import read_kernel_config
            from pypto.runtime.device_runner import (
                _generated_cache_identity,
                _generated_code_key,
            )

            for kernel in read_kernel_config(config_path).KERNELS:
                source = Path(kernel["source"])
                expected = sidecars.setdefault(source.resolve(), set())
                if kernel.get("external") or kernel.get("builtin") or kernel.get("vpto_sources"):
                    # These never have source-adjacent binaries; their content
                    # and toolchain identity are checked by the runtime cache.
                    continue
                stem = source.stem
                if _generated_code_key(kernel) is not None:
                    stem += f"_{_generated_cache_identity(kernel)}"
                    suffix = ".so" if platform.endswith("sim") else ".o"
                    expected.add((source.with_name(stem + suffix),))
                else:
                    expected.add((source.with_name(stem + ".so"), source.with_name(stem + ".o")))

        for sub in ("kernels", "orchestration"):
            root = base / sub
            if not root.is_dir():
                continue
            for cpp in root.rglob("*.cpp"):
                groups = sidecars.get(cpp.resolve()) if sub == "kernels" else None
                if groups is None:
                    groups = {(cpp.with_suffix(".so"), cpp.with_suffix(".o"))}
                cpp_mtime = cpp.stat().st_mtime
                for siblings in groups:
                    existing = [p for p in siblings if p.is_file()]
                    if not existing or any(p.stat().st_mtime < cpp_mtime for p in existing):
                        stale.append(cpp)
                        break
    return stale


def _format_stale_paths(stale: list[Path], work_dir: Path, max_show: int = 5) -> str:
    """Render a comma-separated list of stale cpp paths relative to
    *work_dir*, truncated to *max_show* entries with a ``(+N more)`` tail
    when the list is longer."""
    rels = [str(p.relative_to(work_dir)) for p in stale]
    if len(rels) <= max_show:
        return ", ".join(rels)
    head = ", ".join(rels[:max_show])
    return f"{head} (+{len(rels) - max_show} more)"


def _setup_runtime_dir(runtime_dir: str, *, compile_label: str, platform: str) -> Path:
    """Validate *runtime_dir*; rebuild kernel cpps from edited ``.pto`` files
    and drop cached binaries when registered code has no fresh sidecar.

    Raises ``ValueError`` if the directory does not exist.
    """
    work_dir = Path(runtime_dir)
    if not work_dir.is_dir():
        raise ValueError(f"runtime_dir does not exist: {work_dir}")
    print(f"[RUN] runtime_only: skipping {compile_label}, using {work_dir}", flush=True)
    # pto -> cpp: splices updated ptoas body into kernel cpps, bumping their
    # mtime so the cpp -> .so check below picks them up.
    from pypto.runtime.debug.pto_rebuild import rebuild_kernel_cpp_from_pto
    rebuild_kernel_cpp_from_pto(work_dir)
    stale = _stale_cpps(work_dir, platform=platform)
    if stale:
        from pypto.runtime.debug.replay import invalidate_binary_cache
        invalidate_binary_cache(work_dir)
        print(
            f"[cpp->.so] cpp edits or missing binaries detected "
            f"({len(stale)} file(s)): {_format_stale_paths(stale, work_dir)}; rebuilding",
            flush=True,
        )
    else:
        print("[cpp->.so] no cpp edits since last build; reusing cached binaries", flush=True)
    return work_dir


def _validate_unique_spec_names(specs: list[TensorSpec | ScalarSpec]) -> None:
    """Reject names that would collapse when specs are converted to mappings."""
    names = [spec.name for spec in specs]
    duplicate_names = sorted({name for name in names if names.count(name) > 1})
    if duplicate_names:
        raise ValueError(f"duplicate spec names: {duplicate_names}")


def _effective_scalar_specs(
    scalar_specs: list[ScalarSpec],
    data_dir: Path | None,
) -> dict[str, ScalarSpec]:
    """Return scalar specs with golden-data values applied, preserving flags."""
    if data_dir is None:
        return {spec.name: spec for spec in scalar_specs}

    _require_files(data_dir, (("in", f"{spec.name}.pt") for spec in scalar_specs))

    effective = {}
    for spec in scalar_specs:
        cached = torch.load(data_dir / "in" / f"{spec.name}.pt", weights_only=True)
        if not isinstance(cached, torch.Tensor) or cached.ndim != 0:
            shape = tuple(cached.shape) if isinstance(cached, torch.Tensor) else type(cached).__name__
            raise ValueError(f"{spec.name}.pt must contain a 0-dim torch.Tensor, got {shape}")
        if cached.dtype != spec.dtype:
            raise ValueError(
                f"{spec.name}.pt dtype mismatch: spec={spec.dtype} cache={cached.dtype}"
            )
        effective[spec.name] = ScalarSpec(
            name=spec.name,
            dtype=spec.dtype,
            value=cached,
            compile_runtime=spec.compile_runtime,
            benchmark_step=spec.benchmark_step,
        )
    return effective


class _InvalidTensor(ValueError):
    """A generated or saved tensor is incompatible with its expected host buffer."""


def _check_tensor(directory: Path, spec: TensorSpec, value: torch.Tensor, shape: Sequence[int]) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != spec.dtype:
        raise _InvalidTensor(f"{directory}/{spec.name}.pt: expected tensor dtype {spec.dtype}")
    if not _matches_shape(tuple(shape), value.shape):
        raise _InvalidTensor(f"{directory}/{spec.name}.pt: shape {list(value.shape)}, expected {list(shape)}")


def _prepare_inputs(
    specs: list[TensorSpec | ScalarSpec],
    tensor_specs: list[TensorSpec],
    scalar_specs: list[ScalarSpec],
    data_dir: Path | None,
    work_dir: Path,
    save_data: bool = True,
    require_outputs: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, ScalarSpec]]:
    """Build the dispatch buffers and effective scalars for the runtime stage.

    With *data_dir* set, load tensors and scalars from ``{data_dir}/in/``.
    Otherwise generate from *specs* and, when *save_data* is True, persist into
    ``{work_dir}/data/in/``. Set *save_data* False to skip the on-disk ``.pt``
    snapshot (validation still runs against the in-memory golden); useful when
    inputs are large (e.g. full-model weights) and golden replay is not needed.

    The returned tensors are the buffers the device is handed, and nothing
    writes to them before :func:`_dispatch` — :func:`_compute_golden` runs
    first and clones what it needs — so no separate pristine copy is kept.

    Set *require_outputs* False to replay the inputs alone: only ``in/`` has to
    be present, for a *data_dir* captured from a program with no golden.

    Raises ``ValueError`` on missing files or incompatible cached values.
    """
    _validate_unique_spec_names(specs)

    if data_dir is None:
        tensors = {spec.name: spec.create_tensor() for spec in tensor_specs}
        scalar_specs_eff = _effective_scalar_specs(scalar_specs, data_dir)
        if save_data:
            in_dir = work_dir / "data" / "in"
            _save_tensors(
                in_dir,
                {s.name: tensors[s.name] for s in tensor_specs if s.is_input},
            )
            _save_tensors(in_dir, {s.name: s.value for s in scalar_specs})
        return tensors, scalar_specs_eff

    required = [
        (subdir, name)
        for spec in (*tensor_specs, *scalar_specs)
        for subdir, name in _required_files(spec)
        if require_outputs or subdir == "in"
    ]
    _require_files(data_dir, required)
    print(f"[RUN]   cache hit: {data_dir / 'in'}", flush=True)

    # Load inputs + inout initial values from {dir}/in/. A pure output carries
    # no input data, so its host buffer -- the read-back destination -- stays
    # zero-init rather than re-running the spec's init_value.
    input_names = [s.name for s in tensor_specs if s.is_input]
    tensors = _load_tensors(data_dir, "in", input_names)
    for spec in tensor_specs:
        if spec.is_input:
            # Resident packing happens later, after loading the logical host tensor.
            _check_tensor(data_dir / "in", spec, tensors[spec.name], spec.shape)
        else:
            tensors[spec.name] = torch.zeros(spec.shape, dtype=spec.dtype)

    scalar_specs_eff = _effective_scalar_specs(scalar_specs, data_dir)

    return tensors, scalar_specs_eff


def _validate_initial_inputs(tensor_specs: list[TensorSpec], tensors: dict[str, torch.Tensor]) -> None:
    """Check the initial snapshot, including InOut values, before execution or offline comparison."""
    for spec in tensor_specs:
        if spec.validate_input is not None:
            spec.validate_input(tensors)


def _ordered_args(
    specs: list[TensorSpec | ScalarSpec],
    tensors: dict[str, torch.Tensor],
    scalar_specs_eff: dict[str, ScalarSpec],
    *,
    ctypes_scalars: bool,
    benchmark_dispatch_index: int | None = None,
    overrides: dict[str, Any] | None = None,
    recheck_inputs: bool = False,
) -> list[Any]:
    """Positional dispatch args in spec order.

    Spec order *is* the compiled parameter order:
    :func:`_validate_compiled_spec_abi` rejects any artifact whose parameter
    names differ from the spec names element by element, so no name-keyed
    reordering is needed here.

    An L2 dispatch takes ctypes scalars; an L3 dispatch takes the 0-dim
    value tensor. *benchmark_dispatch_index* advances a stepped scalar to its
    value for that physical benchmark dispatch. *overrides* substitutes a
    device-side handle for a tensor spec's host buffer, which is how the
    resident path passes its ``DeviceTensor`` / ``StackedDeviceTensor``.
    """
    overrides = overrides or {}
    args: list[Any] = []
    for spec in specs:
        if isinstance(spec, TensorSpec):
            if recheck_inputs and spec.validate_input is not None and spec.name not in overrides:
                spec.validate_input(tensors)
            args.append(
                overrides[spec.name] if spec.name in overrides else tensors[spec.name]
            )
            continue
        scalar = scalar_specs_eff[spec.name]
        if ctypes_scalars:
            args.append(scalar.to_ctypes())
        elif benchmark_dispatch_index is None:
            args.append(scalar.value)
        else:
            args.append(scalar.value_for_benchmark_dispatch(benchmark_dispatch_index))
    return args


def _dispatch(
    compiled: Any,
    specs: list[TensorSpec | ScalarSpec],
    tensors: dict[str, torch.Tensor],
    scalar_specs_eff: dict[str, ScalarSpec],
    cfg: Any,
) -> None:
    """Dispatch *compiled* once in orchestration param order.

    One call shape for both levels: ``CompiledProgram`` and
    ``DistributedCompiledProgram`` are both callable with a ``RunConfig``. They
    differ only in scalar marshalling — L3 reads args through the fork-inherited
    shared mapping and takes Python scalars, L2 takes ctypes.
    """
    ordered = _ordered_args(
        specs, tensors, scalar_specs_eff, ctypes_scalars=not _is_l3(compiled)
    )
    compiled(*ordered, config=cfg)


def _is_l3(compiled: Any) -> bool:
    """True if *compiled* is an L3 ``DistributedCompiledProgram`` (not L2 single-chip).

    Used to route benchmarking: L2 goes through :func:`_run_benchmark`
    (``ChipWorker``); L3 goes through :func:`_run_benchmark_l3` (non-resident) or
    :func:`_run_l3_resident` (resident), which fold the forked chip workers'
    per-rank ``[STRACE]`` markers into per-round timing.
    """
    try:
        from pypto.ir.distributed_compiled_program import DistributedCompiledProgram
    except ImportError:
        return False
    return isinstance(compiled, DistributedCompiledProgram)


# Default benchmark loop sizes shared by L2 and L3, overridable per run via
# PYPTO_BENCH_ROUNDS / PYPTO_BENCH_WARMUP (see :func:`_bench_loop_sizes`).
# Performance callers pin these explicitly; correctness CI disables benchmarking.
_BENCH_ROUNDS_DEFAULT = 100
_BENCH_WARMUP_DEFAULT = 5


def _env_flag(name: str) -> bool:
    """True when env var *name* holds anything but empty / ``0`` / ``false``."""
    return os.environ.get(name, "").strip() not in ("", "0", "false", "False")


def _bench_enabled() -> bool:
    """True when ``PYPTO_BENCH`` is set truthy.

    Benchmarking is entirely env-driven so no model file needs a ``--benchmark``
    flag and ``run`` needs no extra parameters. Performance callers set
    ``PYPTO_BENCH=1`` and every ``run`` call then times the kernel over
    :func:`_bench_loop_sizes` rounds (warmup discarded).
    """
    return _env_flag("PYPTO_BENCH")


def _bench_env_int(name: str, default: int, minimum: int) -> int:
    """Read env var *name* as an int >= *minimum*, falling back to *default*.

    A malformed or out-of-range value warns and uses the default rather than
    raising: a mistyped tuning knob must not fail an otherwise good run.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = minimum - 1
    if value < minimum:
        print(
            f"[RUN]   ignoring {name}={raw!r} (want an integer >= {minimum}); "
            f"using {default}",
            flush=True,
        )
        return default
    return value


def _bench_loop_sizes() -> tuple[int, int]:
    """``(rounds, warmup)`` for this run, from the env or the defaults.

    Overriding matters because one size does not fit every kernel: the
    100-round default is ~0.1 s of device time for a decode step but minutes for
    a long prefill or a multi-card L3 run, and while iterating on a kernel a
    handful of rounds is usually enough. Both are read per run (not cached), so
    a sweep can vary them between :func:`run` calls in one process.

    Performance comparisons must use the same explicit loop sizes. Warmup is
    allowed to be 0; rounds must be at least 1.
    """
    return (
        _bench_env_int("PYPTO_BENCH_ROUNDS", _BENCH_ROUNDS_DEFAULT, 1),
        _bench_env_int("PYPTO_BENCH_WARMUP", _BENCH_WARMUP_DEFAULT, 0),
    )


def _resident_loop_sizes() -> tuple[int, int]:
    """:func:`_bench_loop_sizes` with ``warmup`` forced to at least 1.

    The resident L3 path spends its first warmup launch on the validation
    dispatch, so ``warmup=0`` would emit ``rounds + 1`` dispatches per rank
    against a declared ``rounds + 0`` and stop segmenting evenly.
    """
    rounds, warmup = _bench_loop_sizes()
    return rounds, max(warmup, 1)


def _benchmark_unavailable(error: RuntimeError) -> bool:
    """True only for the optional-profiling failure emitted by the runtime."""
    return "no [STRACE] markers captured" in str(error)


def _run_benchmark(
    compiled: Any,
    specs: list[TensorSpec | ScalarSpec],
    tensors: dict[str, torch.Tensor],
    scalar_specs_eff: dict[str, ScalarSpec],
    cfg: Any,
    rounds: int,
    warmup: int,
) -> Any:
    """:func:`_benchmark_and_report` for an L2 single-chip ``CompiledProgram``.

    ``benchmark`` opens one :class:`~pypto.runtime.ChipWorker` for it.
    """
    _reject_stepped(
        scalar_specs_eff.values(),
        "L2 benchmark does not support ScalarSpec benchmark_step",
    )
    return _benchmark_and_report(
        compiled, specs, tensors, scalar_specs_eff, cfg, rounds, warmup, l3=False
    )


def _benchmark_and_report(
    compiled: Any,
    specs: list[TensorSpec | ScalarSpec],
    tensors: dict[str, torch.Tensor],
    scalar_specs_eff: dict[str, ScalarSpec],
    cfg: Any,
    rounds: int,
    warmup: int,
    *,
    l3: bool,
) -> Any:
    """Register *compiled* once, time *rounds* launches, print the report block.

    Delegates to :func:`pypto.runtime.benchmark`, which registers once and reads
    each launch's on-NPU span tree from the runtime's ``[STRACE]`` markers. Args
    are built in spec order by :func:`_ordered_args`, exactly as :func:`_dispatch`
    does. The two levels differ only in marshalling — an L3 dispatch reads IO
    through the fork-inherited shared mapping and takes the 0-dim value tensor,
    an L2 dispatch takes ctypes — and in keeping CommDomains across rounds.
    Returns the :class:`~pypto.runtime.BenchmarkStats`, or ``None`` when the
    runtime emits no markers (built without ``SIMPLER_PROFILING``).
    """
    from pypto.runtime import benchmark

    if l3:
        # The forked workers read these buffers through the inherited mapping;
        # validation (already done) read the device outputs back from them.
        _share_in_place(tensors)
    ordered = _ordered_args(specs, tensors, scalar_specs_eff, ctypes_scalars=not l3, recheck_inputs=True)
    # Benchmarks model serving's steady-state dispatch: retain CommDomains
    # across rounds and let kernels clear their own signal windows.
    persistent = {"persistent": True, "reset_persistent_windows": False} if l3 else {}
    stats = None
    with _Stage("benchmark"):
        try:
            # The benchmark is a second, independent dispatch, so it takes the
            # same config as the correctness run — a program that sizes its
            # rings for one must size them for the other or it validates and
            # then deadlocks.
            stats = benchmark(
                compiled, ordered,
                rounds=rounds, warmup=warmup,
                config=cfg,
                **persistent,
            )
        except RuntimeError as e:
            if not _benchmark_unavailable(e):
                raise
            print(f"[RUN]   benchmark unavailable: {e}", flush=True)
            stats = None
    if stats is None:
        return None
    _report_bench(stats, compiled, l3=l3, resident=False)
    return stats


def _report_bench(stats: Any, compiled: Any, *, l3: bool, resident: bool) -> None:
    """Print the benchmark headline, rank samples, tagged tasks and run context."""
    use_aicore = not any(inv.effective_us > 0 for inv in stats.invocations) and any(
        _aicore_wall_us(inv) for inv in stats.invocations
    )
    if use_aicore:
        _report_aicore_wall(stats, l3=l3)
    else:
        _report_effective(stats)
        if l3:
            _report_l3_per_rank(stats)
    _report_raw_samples(stats, use_aicore=use_aicore)
    _report_task_slots(stats)
    if l3:
        _report_l3_detail(stats, compiled, resident=resident)


_TASK_SLOT_RE = re.compile(r"\.task_slot_(\d+)$")


def _report_task_slots(stats: Any) -> None:
    """Print per-rank task-timing slot windows captured during the benchmark.

    No-op unless the orchestration tags tasks with ``set_task_timing_slot``.
    Per slot: ``fin_us`` is the slot's finish (``ts + dur``) from the run's
    device-clock origin, ``dur_us`` its own dispatch-to-finish window, and
    ``dfin_us`` the per-round finish minus the previous tagged slot's finish.
    Repeated spans of one slot in a dispatch merge into one
    ``min(ts)``..``max(ts + dur)`` window, and ``dfin_us`` pairs only the
    dispatches that carry both slots. Each is the median over measured
    dispatches, followed by the per-dispatch ``fin_us`` lists.
    """
    by_pid: dict[int, dict[int, dict[int, tuple[float, float]]]] = {}
    for iv in sorted(stats.invocations or [], key=lambda i: (i.pid, i.inv)):
        windows: dict[int, tuple[float, float]] = {}
        for span in iv.spans:
            m = _TASK_SLOT_RE.search(span.name)
            if m and span.is_device:
                slot = int(m.group(1))
                start, fin = span.ts, span.ts + span.dur
                if slot in windows:
                    start = min(start, windows[slot][0])
                    fin = max(fin, windows[slot][1])
                windows[slot] = (start, fin)
        for slot, (start, fin) in windows.items():
            rank = by_pid.setdefault(iv.pid, {})
            rank.setdefault(slot, {})[iv.inv] = (fin / 1000.0, (fin - start) / 1000.0)
    if not by_pid:
        return
    print(f"[RUN]   task slots: ranks={len(by_pid)}", flush=True)
    for pid in sorted(by_pid):
        slots = by_pid[pid]
        prev = None
        for slot in sorted(slots):
            fins = [fin for fin, _ in slots[slot].values()]
            durs = [dur for _, dur in slots[slot].values()]
            line = (
                f"[RUN]     rank {pid} task_slot {slot}: n={len(fins)} "
                f"fin_us={statistics.median(fins):.1f} dur_us={statistics.median(durs):.1f}"
            )
            if prev is not None:
                deltas = [
                    fin - slots[prev][inv][0]
                    for inv, (fin, _) in slots[slot].items()
                    if inv in slots[prev]
                ]
                if deltas:
                    line += f" dfin_us={statistics.median(deltas):.1f}"
            print(line, flush=True)
            print(f"[RUN]       raw fin_us={[round(f, 1) for f in fins]}", flush=True)
            prev = slot


def _eff_summary(samples: Any, *, digits: int = 1) -> tuple[int, str] | None:
    """``(n, "min=... median=... mean=... max=...")``, or ``None`` for no timing.

    Zero denotes a missing timing sample. The returned count covers the
    positive samples used for the summary.
    """
    eff = [e for e in samples if e > 0.0]
    if not eff:
        return None
    return len(eff), (
        f"min={min(eff):.{digits}f} median={statistics.median(eff):.{digits}f} "
        f"mean={statistics.fmean(eff):.{digits}f} max={max(eff):.{digits}f}"
    )


def _report_effective(stats: Any) -> None:
    """Print the max-rank ``effective_us (...)`` summary.

    For L3 it is the per-round max across ranks (slowest rank bounds the round);
    the flatten fallback pools
    every rank's per-dispatch samples into the same window.

    The Effective window is the framework's post-graph-build execution window
    (``orch``∪``sched``), read from ``BenchmarkStats.per_round("effective")``
    so the span names come from the installed runtime. The aggregate covers the
    measured rounds; warmup is excluded.
    """
    if stats.all_zero_device:
        print(
            "[RUN]   effective_us unavailable: no device-domain spans "
            "(sim platform or non-profiling build)",
            flush=True,
        )
        return
    summary = _eff_summary(stats.per_round("effective"))
    if summary is None:
        print("[RUN]   effective_us unavailable: no orch/sched spans captured", flush=True)
        return
    rounds, line = summary
    print(f"[RUN]   effective_us ({rounds} rounds) {line}", flush=True)


def _aicore_wall_us(invocation: Any) -> float | None:
    """Read the A5 business-kernel window from the runtime's measured launch."""
    return next((span.dur_us for span in invocation.spans if span.name == "chip.run.runner_run.aicore_wall"), None)


def _report_aicore_wall(stats: Any, *, l3: bool) -> None:
    """Sum dispatches per rank and round, then report the max-rank series."""
    rows = stats.rounds_dispatches if l3 else [{inv.pid: [inv]} for inv in stats.invocations]
    totals: dict[int, list[float]] = {}
    if len(rows) == stats.rounds and not (stats.fallback_flattened or getattr(stats, "unstable_dispatch_slots", False)):
        for row in rows:
            for pid, invocations in row.items():
                durations = [_aicore_wall_us(inv) or 0.0 for inv in invocations]
                total = sum(durations) if all(math.isfinite(duration) and duration > 0 for duration in durations) else 0.0
                totals.setdefault(pid, []).append(total)

    if not totals or any(len(values) != stats.rounds or min(values) <= 0 for values in totals.values()):
        print("[RUN]   aicore_wall_us unavailable: incomplete rank or dispatch timing", flush=True)
        return
    summary = _eff_summary(map(max, zip(*totals.values(), strict=True)), digits=2)
    print(f"[RUN]   aicore_wall_us ({stats.rounds} rounds) {summary[1]}", flush=True)
    if l3:
        for pid, values in sorted(totals.items()):
            print(f"[RUN]     rank {pid}: aicore_wall_us {_eff_summary(values, digits=2)[1]}", flush=True)


def _report_raw_samples(stats: Any, *, use_aicore: bool = False) -> None:
    """Print every measured dispatch's raw sample for the reported metric, per rank.

    Reads :attr:`BenchmarkStats.invocations` — the flat per-dispatch list —
    rather than the per-round grid, so it works for L2 (one rank, one dispatch per round),
    for L3, and for the L3 flatten fallback where ``per_rank`` returns ``{}`` and
    the summary lines are the least trustworthy.

    Samples are in ``inv`` order (warmup already dropped), so the sequence shows
    drift directly. AICore wall blocks identify their metric in the header.
    """
    if not stats.invocations:
        return
    by_pid: dict[int, list[Any]] = {}
    for iv in sorted(stats.invocations, key=lambda i: (i.pid, i.inv)):
        by_pid.setdefault(iv.pid, []).append(iv)
    head = (
        f"[RUN]   raw samples: ranks={len(by_pid)} rounds={stats.rounds} warmup={stats.warmup}"
    )
    if stats.fallback_flattened or (use_aicore and getattr(stats, "unstable_dispatch_slots", False)):
        head += " fallback_flattened=1"
    if use_aicore:
        head += " metric=aicore_wall_us"
    print(head, flush=True)
    field = "aicore_wall_us" if use_aicore else "eff_us"
    for pid in sorted(by_pid):
        samples = ([round(_aicore_wall_us(iv) or 0.0, 3) for iv in by_pid[pid]] if use_aicore
                   else [round(iv.effective_us, 1) for iv in by_pid[pid]])
        print(f"[RUN]     rank {pid} raw n={len(samples)} {field}={samples}", flush=True)


def _report_l3_detail(stats: Any, compiled: Any, *, resident: bool) -> None:
    """Print an L3 context line complementing :func:`_report_effective`.

    Surfaces the L3-only aggregates the new ``BenchmarkStats`` exposes: the
    cross-rank host-timeline ``union`` window and the host wall — plus the rank
    count and a ``fallback_flattened`` note when per-round segmentation was not
    possible. The ``kernel=`` / ``l3_resident=1`` tokens are preserved for
    dashboards that grep them.
    """
    kernel = Path(compiled.output_dir).name if getattr(compiled, "output_dir", None) else "unknown"
    kernel = re.sub(r"_\d{8}_\d{6}$", "", kernel)
    n_ranks = len({pid for ranks in stats.rounds_dispatches for pid in ranks}) if stats.rounds_dispatches else 0
    parts = [
        f"[RUN] benchmark kernel={kernel}",
        "l3_resident=1" if resident else "l3=1",
        f"rounds={stats.rounds}",
        f"ranks={n_ranks}",
    ]
    union = stats.per_round("union")
    if union:
        parts.append(f"host_union_mean_us={statistics.fmean(union):.0f}")
    if stats.host_wall_us:
        parts.append(f"host_mean_us={statistics.fmean(stats.host_wall_us):.0f}")
    if stats.fallback_flattened:
        parts.append("fallback_flattened=1")
    print(" ".join(parts), flush=True)


def _report_l3_per_rank(stats: Any) -> None:
    """Print each rank's Effective summary for an L3 run, with its dispatches.

    Uses ``BenchmarkStats.per_rank("effective")`` — ``{pid: [per-round ...]}``
    where each round entry is that rank's summed dispatch Effective window — to
    surface the cross-card imbalance the headline (per-round max across ranks)
    hides. No-op for L2 and the flatten fallback (``per_rank`` returns ``{}``).

    A rank entry **sums** that card's dispatches, so each rank line is followed
    by one nested ``slot`` line per dispatch, labelled with the orchestration
    ``dispatch_tasks()`` name. ``slot`` is the dispatch's position within its
    rank's round, so slot ``s`` is the same dispatch in every round and nothing
    is summed. Slot lines appear for every rank or none, so the block stays a
    complete table.
    """
    rank_eff = stats.per_rank("effective")
    if not rank_eff:
        return

    def _line(label: str, samples: Any, indent: int) -> None:
        summary = _eff_summary(samples)
        body = f"eff_us {summary[1]}" if summary else "(no timing)"
        print(f"[RUN]{' ' * indent}{label}: {body}", flush=True)

    # Skip the slot breakdown when it would add nothing: an installed pypto
    # predating per_dispatch, no dispatch grid (L2 / flatten fallback), or no
    # rank issuing more than one dispatch per round (every slot line would just
    # restate its rank line).
    per_dispatch_fn = getattr(stats, "per_dispatch", None)
    per_dispatch = (per_dispatch_fn("effective") or {}) if per_dispatch_fn else {}
    if len(per_dispatch) <= len({pid for pid, _slot in per_dispatch}):
        per_dispatch = {}

    tasks = getattr(stats, "dispatch_tasks", dict)() or {}
    by_rank: dict[int, list[tuple[int, str, list[float]]]] = {}
    for key, samples in per_dispatch.items():
        pid, slot = key
        by_rank.setdefault(pid, []).append((slot, tasks.get(key, ""), samples))

    for pid in sorted(rank_eff):
        _line(f"rank {pid}", rank_eff[pid], 5)
        for slot, task, samples in sorted(by_rank.get(pid, []), key=lambda entry: entry[0]):
            _line(f"slot {slot}" + (f" ({task})" if task else ""), samples, 7)


def _run_benchmark_l3(
    compiled: Any,
    specs: list[TensorSpec | ScalarSpec],
    tensors: dict[str, torch.Tensor],
    scalar_specs_eff: dict[str, ScalarSpec],
    cfg: Any,
    rounds: int,
    warmup: int,
) -> Any:
    """:func:`_benchmark_and_report` for a non-resident L3 ``DistributedCompiledProgram``.

    ``benchmark`` opens a ``DistributedWorker`` via ``compiled.prepare()`` and
    folds the forked chip workers' per-rank ``[STRACE]`` markers into per-round
    samples. L3 rejects ``platform=``/``device_id=`` (the device set is fixed at
    compile time), so only ``config=`` is passed.
    """
    # Every stepped driver keeps resident weights and benchmarks on the
    # resident dispatch path, where each physical launch rebuilds its argument
    # list; here one args list would repeat across launches and violate the
    # epoch-stepping contract, so reject rather than support a path nothing
    # reaches (mirrors the L2 reject above).
    _reject_stepped(
        scalar_specs_eff.values(),
        "non-resident L3 benchmark does not support ScalarSpec benchmark_step "
        "(mark the program's weights resident)",
    )
    return _benchmark_and_report(
        compiled, specs, tensors, scalar_specs_eff, cfg, rounds, warmup, l3=True
    )


def _share_in_place(tensors: dict[str, torch.Tensor]) -> None:
    """Make every tensor shared-memory in place (required by the prepared L3 worker).

    A prepared :class:`~pypto.runtime.distributed_runner.DistributedWorker` reads
    per-call IO and resident-weight upload sources through the shared mapping the
    forked chip worker inherits at ``prepare()``, so each buffer must be CPU,
    contiguous and ``share_memory_()`` *before* the fork. Replaces any
    non-contiguous / non-shared tensor with a contiguous shared copy in the same
    dict, so the caller's later :func:`_validate` reads the device-written
    outputs back from these same buffers.
    """
    for name, t in list(tensors.items()):
        if t.is_shared() and t.is_contiguous():
            continue
        tensors[name] = t.cpu().contiguous().share_memory_()


def _strip_ssa_suffix(name: str) -> str:
    """Strip only a terminal ``__ssa_vN`` suffix from a compiled parameter name."""
    base, marker, version = name.rpartition("__ssa_v")
    return base if marker and version.isdigit() else name


def _direction_names() -> dict[Any, str]:
    """``ParamDirection`` -> :attr:`TensorSpec.direction` string, built per call
    so a patched ``ParamDirection`` is never shadowed by a cached map."""
    from pypto.ir import ParamDirection

    return {
        ParamDirection.In: "in",
        ParamDirection.Out: "out",
        ParamDirection.InOut: "inout",
    }


def _abi_error(details: list[str]) -> ValueError:
    """The one ``compiled parameter ABI mismatch (...)`` message shape."""
    return ValueError(
        "compiled parameter ABI mismatch ("
        + "; ".join(details)
        + "); recompile the artifact"
    )


def _matches_shape(artifact: tuple[int, ...], shape: Sequence[int]) -> bool:
    return len(artifact) == len(shape) and all(a == -1 or a == s for a, s in zip(artifact, shape, strict=True))


def _check_param_abi(param_infos: Any, specs: list[TensorSpec | ScalarSpec]) -> None:
    """Reject any drift between the artifact's parameters and *specs*.

    Names first — a collision after SSA stripping, a name only one side has, or
    a differing order (compared, never repaired) — then kind, shape and dtype.
    A compiled ``-1`` dimension is dynamic and accepts the matching concrete
    spec dimension. Type mismatches are collected so one failure reports all of
    them rather than one per recompile. Pure: nothing is written to a spec here.
    """
    from pypto.ir.compiled_program import _to_torch_dtype

    compiled_names = [_strip_ssa_suffix(info.name) for info in param_infos]
    if len(set(compiled_names)) != len(compiled_names):
        raise ValueError("compiled parameters collide after stripping SSA suffixes")

    provided_names = [spec.name for spec in specs]
    missing_specs = sorted(set(compiled_names) - set(provided_names))
    stale_specs = sorted(set(provided_names) - set(compiled_names))
    if missing_specs or stale_specs:
        details = []
        if missing_specs:
            details.append(f"compiled parameters without specs={missing_specs}")
        if stale_specs:
            details.append(f"specs absent from compiled artifact={stale_specs}")
        raise _abi_error(details)
    if compiled_names != provided_names:
        raise _abi_error(
            [f"parameter order spec={provided_names} artifact={compiled_names}"]
        )

    directions = _direction_names()
    mismatches: list[str] = []
    for spec, info in zip(specs, param_infos, strict=True):
        name = spec.name
        artifact_shape = None if info.shape is None else tuple(info.shape)
        try:
            artifact_dtype = _to_torch_dtype(info.dtype)
        except (KeyError, TypeError, ValueError):
            artifact_dtype = None

        if isinstance(spec, ScalarSpec):
            if artifact_shape is not None:
                mismatches.append(
                    f"{name}: expected scalar, artifact is tensor shape={artifact_shape}"
                )
            if directions.get(info.direction) != "in":
                mismatches.append(
                    f"{name}: scalar direction must be In, artifact={info.direction!r}"
                )
        else:
            expected_shape = tuple(spec.shape)
            if artifact_shape is None:
                mismatches.append(f"{name}: expected tensor shape={expected_shape}, artifact is scalar")
            else:
                canonical = _matches_shape(artifact_shape, expected_shape)
                packed = spec.upload_shape is not None and _matches_shape(artifact_shape, spec.upload_shape)
                if not (canonical or packed):
                    mismatches.append(f"{name}: shape spec={expected_shape} artifact={artifact_shape}")
                elif packed and (canonical or directions.get(info.direction) != "in"):
                    mismatches.append(f"{name}: packed ABI requires an unambiguous input-only parameter")

        if artifact_dtype != spec.dtype:
            mismatches.append(
                f"{name}: dtype spec={spec.dtype} artifact={artifact_dtype}"
            )

    if mismatches:
        raise _abi_error(mismatches)


def _stamp_directions(
    specs: list[TensorSpec | ScalarSpec],
    param_infos: Any,
) -> None:
    """Copy each artifact parameter's direction onto its :class:`TensorSpec`.

    The kernel signature owns direction, so it is copied, never compared: every
    later ``spec.is_output`` / ``spec.is_input`` read resolves against what is
    written here. Runs after :func:`_check_param_abi`, so no spec is stamped
    from an artifact already known to disagree.
    """
    directions = _direction_names()
    unknown: list[str] = []
    for spec, info in zip(specs, param_infos, strict=True):
        if not isinstance(spec, TensorSpec):
            continue
        spec.direction = directions.get(info.direction)
        if spec.direction is None:
            unknown.append(f"{spec.name}: unknown artifact direction {info.direction!r}")
    if unknown:
        raise _abi_error(unknown)


def _validate_compiled_spec_abi(
    compiled: Any,
    specs: list[TensorSpec | ScalarSpec],
    *,
    require_metadata: bool = False,
) -> None:
    """Validate the spec ABI of a live compiled artifact and stamp directions.

    Signature-driven JIT compilation does not consume tensor sample arguments,
    so a successful compile alone cannot prove that the caller's specs still
    match the annotated program. Compare the normalized parameter name, kind,
    shape, and dtype before either compile-only success or replay, then copy
    each parameter's direction onto its spec.

    Offline validation with a runtime directory requires metadata even
    when a lightweight test double would otherwise skip the ABI check.
    """
    metadata_getter = getattr(compiled, "_get_metadata", None)
    metadata = metadata_getter() if callable(metadata_getter) else None
    if not isinstance(metadata, tuple) or len(metadata) != 3:
        if require_metadata:
            raise ValueError("runtime artifact has no parameter metadata")
        return

    param_infos, _, _ = metadata
    regular_infos = [info for info in param_infos if not getattr(info, "is_distributed", False)]
    _check_param_abi(regular_infos, specs)
    _stamp_directions(specs, regular_infos)


def _l3_pure_out_names(compiled: Any) -> set[str]:
    """Names of write-only L3 parameters that need no resident initialization."""
    from pypto.ir import ParamDirection

    param_infos, _, _ = compiled._get_metadata()
    return {
        _strip_ssa_suffix(p.name)
        for p in param_infos
        if p.direction == ParamDirection.Out
    }


def _alloc_empty_stacked_tensor(rt: Any, spec: TensorSpec) -> Any:
    """Allocate one uninitialized shard per rank for a pure ``Out`` resident."""
    from pypto.runtime import StackedDeviceTensor

    shape = tuple(spec.shape)
    if len(shape) < 2 or shape[0] < 1:
        raise ValueError(
            f"TensorSpec {spec.name!r}: resident=\"stacked\" needs shape [B, *tail], got {shape}"
        )
    worker_ids = tuple(range(int(shape[0])))
    shards = []
    try:
        for wid in worker_ids:
            shards.append(
                rt.alloc_tensor(shape[1:], spec.dtype, init=None, worker_id=wid)
            )
        return StackedDeviceTensor(shards, shape, worker_ids)
    except Exception:
        for shard, wid in zip(shards, worker_ids, strict=False):
            try:
                rt.free_tensor(shard, worker_id=wid)
            except Exception:  # noqa: BLE001 - preserve the allocation/construction error
                pass
        raise


def _stacked_nz_argument(rt: Any, storage: Any) -> Any:
    """Bind packed NZ storage with logical dimensions and whole-rank blocked views."""
    from pypto.runtime import StackedDeviceTensor

    ranks, column_blocks, row_blocks, block_rows, block_cols = storage.full_shape
    matrix = (row_blocks * block_rows, column_blocks * block_cols)
    tail = storage.full_shape[1:]

    def shard_views(shape):
        return tuple(
            rt.view_tensor(shard, shape, worker_id=worker_id)
            for shard, worker_id in zip(storage.shards, storage.worker_ids, strict=True)
        )

    blocked = shard_views((1, *tail))

    class StackedNZArgument(StackedDeviceTensor):
        def __getitem__(self, key):
            # NZ host orchestration keeps the batch axis in a whole-rank slice.
            if isinstance(key, tuple) and len(key) == 5 and isinstance(key[0], slice):
                start, stop, step = key[0].indices(ranks)
                if stop == start + 1 and step == 1 and all(
                    isinstance(axis, slice) and axis.indices(size) == (0, size, 1)
                    for axis, size in zip(key[1:], tail, strict=True)
                ):
                    return blocked[start]
            return super().__getitem__(key)

    return StackedNZArgument(shard_views(matrix), (ranks, *matrix), storage.worker_ids)


def _readback_resident_outputs(
    rt: Any,
    resident_specs: list[TensorSpec],
    resident_handles: list[tuple[str, Any, bool, int]],
    tensors: dict[str, torch.Tensor],
) -> None:
    """D2H the final device state of every resident+output spec into its host tensor.

    A resident spec marked ``is_output`` is a read-write state buffer (e.g. a KV
    cache): uploaded once, updated in place on-device, and — unlike a plain output
    — never read back per dispatch. Before validation we read each such buffer
    back **once** into ``tensors[name]`` (the shared host buffer :func:`_validate`
    reads as the device output). ``"stacked"`` uses ``copy_stacked_from`` (per-shard
    D2H); a whole-tensor buffer uses ``copy_from`` on its owning card.
    """
    out_names = {s.name for s in resident_specs if s.is_output}
    for name, handle, is_stacked, wid in resident_handles:
        if name not in out_names:
            continue
        if is_stacked:
            if not hasattr(rt, "copy_stacked_from"):
                raise ValueError(
                    f"TensorSpec {name!r}: resident=\"stacked\" read-back validation needs "
                    f"a pypto runtime exposing DistributedWorker.copy_stacked_from; "
                    f"this runtime lacks it."
                )
            rt.copy_stacked_from(handle, tensors[name])
        else:
            rt.copy_from(
                tensors[name].data_ptr(), handle.data_ptr, handle.nbytes, worker_id=wid
            )


def _packed_resident_inputs(
    compiled: Any, specs: list[TensorSpec | ScalarSpec], tensors: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Select packing from the loaded artifact ABI, including on runtime-dir replay."""
    candidates = [s for s in specs if isinstance(s, TensorSpec) and s.pack_for_upload is not None]
    if not candidates:
        return {}
    infos, _, _ = compiled._get_metadata()
    shapes = {_strip_ssa_suffix(info.name): info.shape for info in infos}
    packed = {}
    for spec in candidates:
        assert spec.upload_shape is not None and spec.pack_for_upload is not None
        if not _matches_shape(tuple(shapes[spec.name]), spec.upload_shape):
            continue
        value = spec.pack_for_upload(tensors)
        if tuple(value.shape) != tuple(spec.upload_shape) or value.dtype != spec.dtype:
            raise ValueError(f"packed tensor {spec.name!r} must have shape {spec.upload_shape} and dtype {spec.dtype}")
        packed[spec.name] = value
    return packed


def _run_l3_resident(
    compiled: Any,
    specs: list[TensorSpec | ScalarSpec],
    tensors: dict[str, torch.Tensor],
    scalar_specs_eff: dict[str, ScalarSpec],
    cfg: Any,
    golden_outputs: dict[str, torch.Tensor] | None,
    rtol: float,
    atol: float,
    compare_fn: dict[str, Callable],
    benchmark_enabled: bool | None = None,
    window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
    window_memory_source: str = "host",
    persistent: bool = False,
    reset_persistent_windows: bool | None = None,
    readback_outputs: bool = False,
    dump_outputs: Callable[[dict[str, torch.Tensor]], None] | None = None,
) -> Any:
    """Dispatch an L3 program keeping resident weights device-resident.

    Routes through :meth:`DistributedCompiledProgram.prepare` — the only path
    that can build worker-resident :class:`~pypto.runtime.DeviceTensor` buffers
    or bind named Host-window sources. Each resident input / ``InOut`` spec is
    uploaded once via ``rt.alloc_tensor(init=...)`` and reused across the
    validation dispatch and every benchmark round; a pure ``Out`` resident is
    allocated uninitialized. Resident outputs are read back for first-dispatch
    golden validation and for requested final host tensors.

    When *benchmark_enabled* is true (default: :func:`_bench_enabled`), the
    resident weights are reused for :func:`_bench_loop_sizes` timed rounds.
    :func:`pypto.runtime.benchmark` cannot serve this — it owns its own
    ``prepare()``, and a buffer allocated on our worker is invisible to a
    second, separately forked one — so the capture is mirrored here by hand:
    raise the runtime log level to ``v9`` and wrap ``prepare()`` in the
    fd-level ``[STRACE]`` capture (the forked chip workers inherit fd 2 at fork
    time), then parse the markers into a :class:`BenchmarkStats`.

    Validation or *dump_outputs* consumes the first dispatch's outputs.
    Later dispatch failures propagate. *readback_outputs* requests the
    final state after all rounds. Returns a :class:`BenchmarkStats` or ``None``.
    """
    try:
        from pypto.ir.distributed_compiled_program import DistributedCompiledProgram
    except ImportError as e:
        raise ValueError(
            "resident specs require L3 distributed execution, but "
            "DistributedCompiledProgram could not be imported."
        ) from e
    if not isinstance(compiled, DistributedCompiledProgram):
        raise ValueError(
            "resident specs and window_sources are only supported for L3 distributed "
            "programs (a @pl.jit.host kernel compiled with distributed_config)."
        )

    # Per-call IO + resident upload sources must be shared memory before prepare().
    packed = _packed_resident_inputs(compiled, specs, tensors)
    upload = {**tensors, **packed} if packed else tensors
    _share_in_place(upload)
    if packed:
        # Preserve logical inputs for comparisons and expose shared outputs to the caller.
        tensors.update((name, value) for name, value in upload.items() if name not in packed)

    pure_out_names = _l3_pure_out_names(compiled)
    run_config = cfg
    tensor_specs = [spec for spec in specs if isinstance(spec, TensorSpec)]
    resident_specs = [spec for spec in tensor_specs if spec.is_resident]
    bench = _bench_enabled() if benchmark_enabled is None else benchmark_enabled

    def _dispatch_resident(
        dispatch_fn: "Callable[[Any, Callable[[int | None], list[Any]], list], None]",
    ) -> None:
        """Enter ``prepare()``, upload resident weights, run *dispatch_fn*, free.

        *dispatch_fn* is called as
        ``dispatch_fn(rt, ordered_args, resident_handles)`` inside the live
        ``prepare()`` context. ``ordered_args(i)`` advances stepped scalars for
        physical benchmark dispatch ``i``; ``ordered_args(None)`` returns their
        ordinary value.

        The upload / free bracket the dispatch so the resident buffers exist for
        every launch and are always released — even if *dispatch_fn* raises.
        """
        # Benchmarks model serving's steady-state dispatch: retain CommDomains
        # across rounds and let kernels clear their own signal windows. The
        # ordinary validation path stays one-shot unless the caller asks for
        # retained domains or repeated dispatches.
        metadata_getter = getattr(compiled, "_get_metadata", None)
        metadata = metadata_getter() if callable(metadata_getter) else None
        param_infos = metadata[0] if isinstance(metadata, tuple) and len(metadata) == 3 else ()
        external_windows = [
            info for info in param_infos if getattr(info, "is_distributed", False)
        ]
        prepare_kwargs: dict[str, Any] = {}
        if bench:
            prepare_kwargs.update(persistent=True, reset_persistent_windows=False)
        elif persistent:
            prepare_kwargs.update(persistent=True, reset_persistent_windows=reset_persistent_windows)
        if window_sources is not None and not external_windows:
            prepare_kwargs["window_sources"] = window_sources
        if prepare_kwargs:
            # Prewarm the runtime arena with the same ring sizing the dispatch uses.
            prepared = compiled.prepare(run_config, **prepare_kwargs)
        else:
            prepared = compiled.prepare()
        with prepared as rt:
            # (name, handle, is_stacked, worker_id) — is_stacked picks the matching
            # free below; worker_id is the card a whole-tensor buffer was allocated on.
            resident_handles: list[tuple[str, Any, bool, int]] = []
            external_domain = None
            external_tensors: dict[str, Any] = {}
            try:
                if external_windows:
                    if window_memory_source == "host" and window_sources is None:
                        raise ValueError("external Host windows require window_sources")
                    from pypto.runtime import DomainBufferSpec  # noqa: PLC0415

                    world_size = len(rt.dc.device_ids)
                    buffers = [
                        DomainBufferSpec(_strip_ssa_suffix(info.name), tuple(info.shape), info.dtype)
                        for info in external_windows
                    ]
                    external_domain = rt.create_comm_domain(
                        members=tuple(range(world_size)),
                        buffers=buffers,
                        memory_source=window_memory_source,
                        workspace_engines=(),
                        window_sources=window_sources,
                    )
                    external_tensors = {
                        buf.name: external_domain.tensor(buf.name) for buf in buffers
                    }
                for s in resident_specs:
                    if s.resident == "stacked":
                        # Leading-dim sharded: shard i of a [world_size, *tail] weight
                        # placed on card i (identity worker_ids), matching a
                        # ``for r: child(x[r], device=r)`` orchestrator.
                        if s.name in pure_out_names:
                            handle = _alloc_empty_stacked_tensor(rt, s)
                        elif not hasattr(rt, "alloc_stacked_tensor"):
                            raise ValueError(
                                f"TensorSpec {s.name!r}: resident=\"stacked\" needs a pypto runtime "
                                f"exposing DistributedWorker.alloc_stacked_tensor; this runtime lacks it."
                            )
                        else:
                            handle = rt.alloc_stacked_tensor(upload[s.name])
                        resident_handles.append((s.name, handle, True, 0))
                    else:
                        # Whole-tensor resident on a single card: resident is the int
                        # worker id (0, 1, ...) the consuming kernel is dispatched to.
                        wid = int(s.resident)
                        init = None if s.name in pure_out_names else upload[s.name]
                        handle = rt.alloc_tensor(
                            tuple(packed[s.name].shape if s.name in packed else s.shape),
                            s.dtype, init=init, worker_id=wid,
                        )
                        resident_handles.append((s.name, handle, False, wid))
                # Resident weights replace their host buffer in the arg list;
                # everything else stays per-call IO / scalars.
                nz_names = {
                    _strip_ssa_suffix(info.name) for info in param_infos
                    if getattr(info, "layout", None) == "NZ" and len(info.shape or ()) == 5
                }
                resident_args = {
                    name: _stacked_nz_argument(rt, handle) if stacked and name in nz_names else handle
                    for name, handle, stacked, _ in resident_handles
                }

                def _dispatch_args(benchmark_dispatch_index: int | None) -> list[Any]:
                    regular_args = _ordered_args(
                        specs, tensors, scalar_specs_eff,
                        ctypes_scalars=False,
                        benchmark_dispatch_index=benchmark_dispatch_index,
                        overrides=resident_args,
                        # The first dispatch was validated before preparing the worker.
                        recheck_inputs=benchmark_dispatch_index is not None and benchmark_dispatch_index > 0,
                    )
                    if not external_windows:
                        return regular_args
                    regular_iter = iter(regular_args)
                    return [
                        external_tensors[_strip_ssa_suffix(info.name)]
                        if getattr(info, "is_distributed", False)
                        else next(regular_iter)
                        for info in param_infos
                    ]

                dispatch_fn(rt, _dispatch_args, resident_handles)
            finally:
                if external_domain is not None:
                    try:
                        external_domain.release()
                    except Exception as e:  # noqa: BLE001 — best-effort cleanup
                        print(f"[RUN] warning: failed to release external comm domain: {e}", flush=True)
                # Free every resident tensor; a failure on one must not leak the rest.
                for name, handle, is_stacked, wid in resident_handles:
                    try:
                        if is_stacked:
                            rt.free_stacked_tensor(handle)
                        else:
                            rt.free_tensor(handle, worker_id=wid)
                    except Exception as e:  # noqa: BLE001 — best-effort cleanup
                        print(f"[RUN] warning: failed to free resident tensor {name}: {e}", flush=True)

    def _readback_and_validate(rt: Any, resident_handles: list[tuple[str, Any, bool, int]]) -> None:
        # Keep the first warmup's state separate from the initial resident
        # inputs used by later host validators and the caller.
        captured = tensors
        has_host_checks = any(not s.is_resident and s.validate_input is not None for s in tensor_specs)
        if bench and has_host_checks:
            captured = tensors.copy()
            for spec in resident_specs:
                if spec.direction == "inout":
                    captured[spec.name] = torch.empty_like(tensors[spec.name])
        _readback_resident_outputs(rt, resident_specs, resident_handles, captured)
        if dump_outputs is not None:
            dump_outputs(captured)
        elif golden_outputs is not None:
            _validate(
                tensor_specs, captured, golden_outputs, rtol, atol, compare_fn, scalar_specs_eff,
            )

    # Non-benchmark: one validation dispatch, no capture.
    if not bench:
        def _plain_dispatch(rt: Any, ordered_args: Callable, resident_handles: list) -> None:
            rt(*ordered_args(None), config=run_config)
            if golden_outputs is not None or dump_outputs is not None or readback_outputs:
                _readback_and_validate(rt, resident_handles)

        _dispatch_resident(_plain_dispatch)
        return None

    # Benchmark: mirror pypto.runtime.benchmark's L3 capture around prepare().
    import sys  # noqa: PLC0415

    # Private helpers: this resident path deliberately reuses benchmark()'s own
    # capture/parse rather than reimplementing the [STRACE] wire handling, but
    # cannot call benchmark() itself (see the docstring).
    from pypto.runtime.bench import (  # noqa: PLC0415
        _STRACE_LOG_LEVEL,
        _capture_fd_stderr,
        _parse_stats_from_strace,
    )
    from pypto.runtime.log_config import configure_log, current_level  # noqa: PLC0415

    rounds, warmup = _resident_loop_sizes()

    def _bench_dispatch(rt: Any, ordered_args: Callable, resident_handles: list) -> None:
        # warmup[0] doubles as the validation dispatch: run once, validate its
        # output (a correctness gate — propagates), then complete warmup + rounds.
        # The parser drops the leading `warmup` dispatches, so this launch is
        # excluded from the samples; the total stays warmup + rounds, which keeps
        # each rank's marker stream evenly segmentable into rounds.
        dispatch_index = 0

        def _run_one() -> None:
            nonlocal dispatch_index
            rt(*ordered_args(dispatch_index), config=run_config)
            dispatch_index += 1

        _run_one()
        if golden_outputs is not None or dump_outputs is not None:
            _readback_and_validate(rt, resident_handles)
        for _ in range(warmup - 1):
            _run_one()
        for _ in range(rounds):
            _run_one()
        if readback_outputs:
            _readback_resident_outputs(rt, resident_specs, resident_handles, tensors)

    prior_level = current_level()
    configure_log(_STRACE_LOG_LEVEL)
    try:
        with tempfile.TemporaryDirectory(prefix="pypto-bench-") as tmp:
            log_path = Path(tmp) / "strace.log"
            try:
                with _capture_fd_stderr(log_path):
                    _dispatch_resident(_bench_dispatch)
            except AssertionError:
                # A golden mismatch already carries its own diagnostic. The
                # capture here runs at v9, so echoing it (tens of MB on a
                # multi-card run) would bury the failing-tensor line above it.
                print(
                    "[RUN]   benchmark [STRACE] capture suppressed: validation "
                    "failed (re-run without PYPTO_BENCH for the runtime log)",
                    file=sys.stderr,
                )
                raise
            except Exception:
                # Echo the diverted setup/runtime stderr so a dispatch failure
                # keeps its diagnostics (matches benchmark()'s L3 path).
                captured = log_path.read_text(encoding="utf-8", errors="replace")
                if captured:
                    print(captured, file=sys.stderr, end="")
                raise
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
    finally:
        configure_log(prior_level)

    stats = _parse_stats_from_strace(
        log_text, rounds=rounds, warmup=warmup, distributed=True
    )
    if not stats.host_wall_us:
        print(
            "[RUN] benchmark unavailable: no [STRACE] markers captured "
            "(runtime built without SIMPLER_PROFILING)",
            flush=True,
        )
        return None
    _report_bench(stats, compiled, l3=True, resident=True)
    return stats


def _reload_from_dir(work_dir: Path, cfg: Any) -> Any:
    """Rebuild the compiled artifact from a ``runtime_dir`` without recompiling.

    ``from_dir`` reads the metadata sidecar each level persists at compile time
    (``distributed_meta.json`` for L3, ``compiled_meta.json`` for L2), so the
    replay handle is callable — and carries the param metadata
    :func:`_validate_compiled_spec_abi` needs to stamp spec directions, which a
    dispatch straight at the directory cannot supply.

    The run's canonical platform and codegen backend override the persisted target, so
    ``--runtime-dir ... -p a2a3 -d 2,3`` replays on the requested target.
    """
    if (work_dir / "distributed_meta.json").exists():
        from pypto.ir import DistributedCompiledProgram

        return DistributedCompiledProgram.from_dir(
            work_dir,
            backend_type=cfg.backend_type,
            platform=cfg.platform,
            distributed_config=cfg.distributed_config,
        )
    from pypto.ir import CompiledProgram

    return CompiledProgram.from_dir(
        work_dir, platform=cfg.platform, backend_type=cfg.backend_type,
    )


def _build_chip_binaries_off_card(work_dir: Path, platform: str) -> None:
    """Run the dispatch-time kernel build now, off the card.

    The on-card dispatch compiles every kernel and orchestration whose binary is
    not already cached, i.e. while it holds the card. This is that same
    device-free build step, run ahead of time: it leaves the per-chip caches the
    dispatch then hits, so the card is only used to execute.
    """
    from pypto.runtime.device_runner import _compile_and_assemble

    next_levels = work_dir / "next_levels"
    chips = [
        chip for chip in (work_dir, *sorted(next_levels.glob("*")))
        if (chip / "kernel_config.py").is_file()
    ]
    if not chips:
        raise RuntimeError(f"no chip build directory with kernel_config.py under {work_dir}")

    for chip in chips:
        with _Stage(f"build kernels [{chip.name}]"):
            try:
                _compile_and_assemble(chip, platform)
            except Exception as error:
                raise RuntimeError(f"kernel build failed for {chip}: {error}") from error


def _compute_golden(
    specs: list[TensorSpec | ScalarSpec],
    tensor_specs: list[TensorSpec],
    scalar_specs_eff: dict[str, ScalarSpec],
    tensors: dict[str, torch.Tensor],
    work_dir: Path,
    data_dir: Path | None,
    golden_fn: Callable | None,
    save_data: bool = True,
) -> dict[str, torch.Tensor]:
    """Produce golden output tensors for validation.

    With *data_dir* set, load from ``{data_dir}/out/``. Otherwise call
    *golden_fn* on a scratch dict (input tensors cloned from *tensors*, pure
    outputs from their own ``init_value``) and, when *save_data* is True,
    persist results into ``{work_dir}/data/out/``.

    The clone is what keeps *tensors* — the buffers the dispatch is about to be
    handed — pristine while *golden_fn* writes its scratch in place. This runs
    before the dispatch, so *tensors* still holds the generated inputs.
    """
    with _Stage("compute golden"):
        if data_dir is not None:
            print(f"[RUN]   cache hit: {data_dir / 'out'}", flush=True)
            outputs = [s for s in tensor_specs if s.is_output]
            cached = _load_tensors(data_dir, "out", [s.name for s in outputs])
            for spec in outputs:
                _check_tensor(data_dir / "out", spec, cached[spec.name], tensors[spec.name].shape)
            return cached

        scratch: dict[str, Any] = {}
        for spec in specs:
            if isinstance(spec, ScalarSpec):
                scratch[spec.name] = scalar_specs_eff[spec.name].to_python()
            elif spec.is_input:
                scratch[spec.name] = tensors[spec.name].clone()
            else:
                scratch[spec.name] = spec.create_tensor()
        golden_fn(scratch)
        golden_outputs = {spec.name: scratch[spec.name] for spec in tensor_specs if spec.is_output}
        if save_data:
            _save_tensors(work_dir / "data" / "out", golden_outputs)
        return golden_outputs


def _save_prepared_snapshot(
    work_dir: Path,
    inputs: dict[str, torch.Tensor],
    golden_outputs: dict[str, torch.Tensor] | None,
) -> None:
    """Publish inputs and optional references together, never merging with an older snapshot."""
    with tempfile.TemporaryDirectory(dir=work_dir) as staging:
        data = Path(staging) / "data"
        _save_tensors(data / "in", inputs)
        if golden_outputs is not None:
            _save_tensors(data / "out", golden_outputs)
        (data / "snapshot.json").write_text(json.dumps({"id": uuid.uuid4().hex}))
        data.rename(work_dir / "data")


def _check_dump_location(dump_root: Path, data_dir: Path) -> None:
    """Keep device outputs separate from saved inputs and references."""
    dest = dump_root.resolve()
    roots = [(data_dir / name).resolve() for name in ("in", "out")]
    protected = set()
    for root in roots:
        if dest.is_relative_to(root) or (dest.exists() and root.exists() and dest.samefile(root)):
            raise ValueError(f"dump directory {dump_root} overlaps golden data in {root}")
        for path in root.glob("*.pt"):
            stat = path.stat()
            protected.add((stat.st_dev, stat.st_ino))

    # A separate directory can still contain links to the original tensors.
    for path in (*dump_root.glob("*.pt"), dump_root / "outputs.json"):
        # A link can point to an input that save_data has yet to create.
        if path.is_symlink() and any(path.resolve().is_relative_to(root) for root in roots):
            raise ValueError(f"dump file {path} overlaps golden data in {data_dir}")
        if path.exists():
            stat = path.stat()
            if (stat.st_dev, stat.st_ino) in protected:
                raise ValueError(f"dump file {path} overlaps golden data in {data_dir}")


@contextmanager
def _dump_lock(directory: Path, *, write: bool) -> Iterator[None]:
    """Readers must see a single capture, even while a different process retries."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, (fcntl.LOCK_EX if write else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Dump directory is in use: {directory}") from error
        yield
    finally:
        os.close(fd)


def _begin_dump(dest: Path, tensor_specs: list[TensorSpec], stack: ExitStack) -> Path:
    """Reserve the destination and invalidate the old capture before dispatch."""
    dest.mkdir(parents=True, exist_ok=True)
    stack.enter_context(_dump_lock(dest, write=True))
    existing = {path.stem for path in dest.glob("*.pt")}
    unexpected = existing - {spec.name for spec in tensor_specs if spec.is_output}
    if unexpected:
        raise ValueError(f"Use a fresh output dump directory. Unexpected tensors: {sorted(unexpected)}")
    (dest / "outputs.json").unlink(missing_ok=True)
    return Path(stack.enter_context(tempfile.TemporaryDirectory(dir=dest)))


def _replay_metadata(data_dir: Path, scalars: dict[str, ScalarSpec]) -> dict:
    """Identify the snapshot and scalar values without rereading model weights."""
    marker = data_dir / "snapshot.json"
    files = {}
    for subdir in ("in", "out"):
        for path in (data_dir / subdir).glob("*.pt"):
            stat = path.stat()
            files[f"{subdir}/{path.name}"] = [stat.st_size, stat.st_mtime_ns]
    return {
        "snapshot": json.loads(marker.read_text()) if marker.is_file() else None,
        "files": files,
        "scalars": {name: [str(s.dtype), repr(s.to_python())] for name, s in scalars.items()},
    }


def _output_sha256(stream: BinaryIO) -> str:
    """Hash the serialized output in bounded chunks, including on Python 3.10."""
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def _load_dump_tensors(
    dump_root: Path,
    data_dir: Path,
    tensor_specs: list[TensorSpec],
    scalar_specs: dict[str, ScalarSpec],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Validate the dispatch schema and all three file sets before comparing results."""
    manifest = json.loads((dump_root / "outputs.json").read_text())
    schema = manifest.get("tensors") if isinstance(manifest, dict) else None
    specs = {spec.name: spec for spec in tensor_specs}
    if not isinstance(schema, dict) or schema.keys() != specs.keys():
        raise ValueError("outputs.json does not match the current tensor names or uses the old format. Repeat the dump.")
    inputs, outputs = set(), set()
    for name, spec in specs.items():
        entry = schema[name]
        direction = entry.get("direction") if isinstance(entry, dict) else None
        if direction not in ("in", "inout", "out") or spec.direction not in (None, direction):
            raise ValueError(f"{name}: invalid or stale tensor direction")
        if direction != "out":
            inputs.add(name)
        if direction != "in":
            outputs.add(name)
        if entry.get("dtype") != str(spec.dtype):
            raise ValueError(f"{name}: dump dtype does not match {spec.dtype}")
        shape = entry.get("shape")
        if not isinstance(shape, list) or not all(type(dim) is int and dim >= 0 for dim in shape):
            raise ValueError(f"{name}: invalid dump shape")
        packed = direction == "in" and spec.upload_shape is not None and _matches_shape(tuple(spec.upload_shape), shape)
        if not packed and not _matches_shape(tuple(spec.shape), shape):
            raise ValueError(f"{name}: dump shape {shape} does not match {spec.shape}")
    if not outputs:
        raise ValueError("no outputs in the dispatch schema")

    def load(directory: Path, names: set[str], scalars: Iterable[str] = ()) -> dict[str, torch.Tensor]:
        expected = names.union(scalars)
        present = {p.stem for p in directory.glob("*.pt")}
        if present != expected:
            raise ValueError(f"{directory}: missing {sorted(expected - present)}, unexpected {sorted(present - expected)}")
        values = {}
        for name in sorted(names):
            path = directory / f"{name}.pt"
            with path.open("rb") as stream:
                if directory == dump_root:
                    if schema[name].get("sha256") != _output_sha256(stream):
                        raise ValueError(f"{path}: missing or mismatched SHA-256. Repeat the dump.")
                    stream.seek(0)
                values[name] = torch.load(stream, weights_only=True)
            _check_tensor(directory, specs[name], values[name], schema[name]["shape"])
        return values

    initial = load(data_dir / "in", inputs, scalar_specs)
    _validate_initial_inputs(tensor_specs, initial)
    # Only pure inputs are passed to comparators. Return the updated InOut from the dump.
    pure_inputs = {name: initial[name] for name in inputs - outputs}
    actuals = load(dump_root, outputs)
    golden = load(data_dir / "out", outputs)
    if manifest.get("replay") is None:
        raise ValueError("Capture has no saved input snapshot. Repeat the dump with golden_data.")
    if manifest["replay"] != _replay_metadata(data_dir, scalar_specs):
        raise ValueError("The snapshot or scalar values differ from the capture. Repeat the dump.")
    return pure_inputs, actuals, golden


def _validate_dump_only(
    dump_dir: str,
    data_dir: Path | None,
    tensor_specs: list[TensorSpec],
    scalar_specs: list[ScalarSpec],
    rtol: float,
    atol: float,
    compare_fn: dict[str, Callable],
    start: float,
    *,
    return_tensors: bool = False,
) -> RunResult:
    """Compare an off-card dump of a replay against ``golden_data/out``.

    The on-card replay only runs kernels (``PYPTO_DUMP_ACTUALS``); this half
    loads those tensors here and applies the entry's own comparators to them,
    so no compile, dispatch or comparison work happens inside the device task.
    """
    if data_dir is None:
        return RunResult(passed=False, error=f"{_VALIDATE_DUMP_ENV} requires golden_data")
    try:
        with _dump_lock(Path(dump_dir), write=False):
            scalar_specs_eff = _effective_scalar_specs(scalar_specs, data_dir)
            inputs, actuals, golden = _load_dump_tensors(Path(dump_dir), data_dir, tensor_specs, scalar_specs_eff)
    except (ValueError, OSError) as e:
        return RunResult(passed=False, error=f"validate dump: {e}")
    tensors = {**inputs, **actuals} if return_tensors else None
    inputs.update({name: spec.value for name, spec in scalar_specs_eff.items()})
    try:
        with _Stage("validate dump"):
            validate_golden(
                actuals, golden, rtol=rtol, atol=atol, compare_fn=compare_fn, inputs=inputs,
            )
    except AssertionError as e:
        total = time.time() - start
        print(f"[RUN] FAIL ({total:.2f}s, validate dump: no compile, no dispatch)", flush=True)
        return RunResult(passed=False, error=str(e), execution_time=total)
    total = time.time() - start
    print(f"[RUN] PASS ({total:.2f}s, validate dump: no compile, no dispatch)", flush=True)
    return RunResult(passed=True, execution_time=total, tensors=tensors)


def _validate(
    tensor_specs: list[TensorSpec],
    tensors: dict[str, torch.Tensor],
    golden_outputs: dict[str, torch.Tensor],
    rtol: float,
    atol: float,
    compare_fn: dict[str, Callable],
    scalar_specs_eff: dict[str, ScalarSpec] | None = None,
) -> None:
    """Compare device outputs against *golden_outputs*. Raises ``AssertionError``."""
    with _Stage("validate"):
        device_outputs = {spec.name: tensors[spec.name] for spec in tensor_specs if spec.is_output}
        validation_inputs = {
            spec.name: tensors[spec.name]
            for spec in tensor_specs
            if not spec.is_output
        }
        validation_inputs.update(
            {
                name: spec.value
                for name, spec in (scalar_specs_eff or {}).items()
            }
        )
        validate_golden(
            device_outputs, golden_outputs,
            rtol=rtol,
            atol=atol,
            compare_fn=compare_fn,
            inputs=validation_inputs,
        )


@contextmanager
def _fresh_compile_config(cfg: Any, a5_default_runtime: str | None = None) -> Iterator[Any]:
    """Select an opted-in A5 runtime for new builds while preserving explicit pass settings."""
    requested = os.environ.get("PYPTO_LIB_A5_RUNTIME", a5_default_runtime)
    if cfg.platform not in ("a5", "a5sim") or requested is None:
        yield cfg
        return

    from pypto.pypto_core import passes

    if passes.PassContext.current() is not None:
        yield cfg
        return

    runtime = passes.runtime_kind_from_name(requested)
    # PyPTO rejects these options when passed both to ir.compile and to a
    # PassContext. Move the caller's values into the context for this compile.
    options = {}
    for field in ("diagnostic_phase", "memory_planner", "enable_software_pipeline"):
        value = getattr(cfg, field)
        if value is not None:
            options[field] = value
    if cfg.enable_software_pipeline:
        options["enable_buffer_ir"] = False
    options.setdefault("diagnostic_phase", passes.get_default_diagnostic_phase())
    with passes.PassContext(
        [], runtime=runtime, verification_level=passes.get_default_verification_level(), **options,
    ):
        yield replace(cfg, diagnostic_phase=None, memory_planner=None, enable_software_pipeline=None)


def _run_pipeline(
    specs: list[TensorSpec | ScalarSpec],
    *,
    stack: ExitStack,
    compile_step: Callable[[Any, Any], Any],
    compile_label: str,
    prologue: Callable[[list[ScalarSpec], Path | None], Any] | None,
    golden_fn: Callable | None,
    golden_data: str | None,
    config: Any | None,
    rtol: float,
    atol: float,
    compare_fn: dict[str, Callable] | None,
    compile_only: bool,
    prepare_only: bool,
    runtime_dir: str | None,
    save_data: bool,
    a5_default_runtime: str | None,
    window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
    window_memory_source: str = "host",
    persistent: bool = False,
    reset_persistent_windows: bool | None = None,
    return_tensors: bool = False,
    prepare_device_dispatch: Callable | None = None,
) -> RunResult:
    """Compile / run / validate body behind :func:`run`.

    *prologue* runs entry-specific spec validation, may raise ``ValueError``,
    and returns whatever state its *compile_step* needs. *compile_step* then
    returns the ``CompiledProgram`` for a fresh compile, given the normalized
    ``RunConfig`` and that state. Everything around the two is identical for
    the ``@pl.jit`` and ``@pl.program`` entries.

    Every other argument is :func:`run`'s and is documented there.

    Returns:
        :class:`RunResult`.
    """
    compare_fn = compare_fn or {}

    if compile_only and runtime_dir is not None:
        return RunResult(passed=False, error="runtime_dir is incompatible with compile_only")
    if prepare_only and compile_only:
        return RunResult(passed=False, error="prepare_only is incompatible with compile_only")
    if prepare_only and runtime_dir is not None:
        return RunResult(passed=False, error="prepare_only is incompatible with runtime_dir")

    data_dir = Path(golden_data) if golden_data is not None else None
    # Publish a prepared snapshot as a unit after validation and the chip build.
    if prepare_only:
        save_data = False
    tensor_specs = [s for s in specs if isinstance(s, TensorSpec)]
    scalar_specs = [s for s in specs if isinstance(s, ScalarSpec)]
    dump_actuals = os.environ.get(_DUMP_ACTUALS_ENV) or None
    validate_dump = os.environ.get(_VALIDATE_DUMP_ENV) or None
    if prepare_only and (dump_actuals or validate_dump):
        return RunResult(passed=False, error="prepare_only cannot dump or validate device outputs")
    if compile_only and (dump_actuals or validate_dump):
        return RunResult(passed=False, error="compile_only cannot dump or validate device outputs")
    if dump_actuals is not None and validate_dump is not None:
        return RunResult(
            passed=False,
            error=f"{_DUMP_ACTUALS_ENV} and {_VALIDATE_DUMP_ENV} are mutually exclusive",
        )

    start = time.time()
    work_dir: Path | None = None

    def _fail(error: str) -> RunResult:
        return RunResult(
            passed=False, error=error,
            execution_time=time.time() - start, work_dir=work_dir,
        )

    compile_state: Any = None
    try:
        cfg = normalize_config(config)
        _validate_unique_spec_names(specs)
        _validate_stepped_swimlane(scalar_specs, cfg)
        if data_dir is not None and not data_dir.is_dir():
            raise ValueError(f"golden_data is not a directory: {data_dir}")
        dump_dir = dump_actuals or validate_dump
        if dump_dir is not None and data_dir is not None:
            _check_dump_location(Path(dump_dir), data_dir)
        if prologue is not None:
            compile_state = prologue(scalar_specs, data_dir)
    except (OSError, ValueError) as e:
        return _fail(str(e))

    if validate_dump is not None:
        if runtime_dir is not None:
            # Read the saved ABI without rebuilding kernels or invalidating caches.
            try:
                artifact = _reload_from_dir(Path(runtime_dir), cfg)
                _validate_compiled_spec_abi(artifact, specs, require_metadata=True)
            except (OSError, TypeError, ValueError) as e:
                return _fail(f"validate dump: {e}")
        return _validate_dump_only(
            validate_dump, data_dir, tensor_specs, scalar_specs,
            rtol, atol, compare_fn, start, return_tensors=return_tensors,
        )

    compiled: Any
    if runtime_dir is not None:
        try:
            work_dir = _setup_runtime_dir(
                runtime_dir, compile_label=compile_label, platform=cfg.platform,
            )
        except ValueError as e:
            return _fail(str(e))
        # Compile was skipped, so there is no live compiled object; rebuild it
        # from the build dir. It is what stamps spec directions and what the
        # dispatch below calls, so this is not an L3-only concern.
        compiled = _reload_from_dir(work_dir, cfg)
    else:
        with _Stage("compile"), _fresh_compile_config(cfg, a5_default_runtime) as compile_cfg:
            if prepare_only:
                # A JIT cache hit can otherwise reuse a previous run's data directory.
                if not compile_cfg.save_kernels_dir:
                    root = Path(os.environ.get("PYPTO_PROG_BUILD_DIR") or "build_output")
                    compile_cfg = replace(compile_cfg, save_kernels_dir=str(root / f"golden_{uuid.uuid4().hex}"))
                elif (Path(compile_cfg.save_kernels_dir) / "data").exists():
                    return _fail("prepare_only requires a fresh save_kernels_dir to protect existing data")
            compiled = compile_step(compile_cfg, compile_state)
            work_dir = Path(compiled.output_dir)

    if cfg.platform == "a5":
        _report_a5_artifact_runtime(compiled, work_dir, cfg)

    # Neither a signature-driven compile (which trusts annotations over tensor
    # samples) nor a runtime-dir replay (which trusts a persisted artifact) can
    # prove the specs still describe the program. Reject stale ones before
    # allocating any input or letting compile-only report success.
    try:
        _validate_compiled_spec_abi(compiled, specs)
    except ValueError as e:
        return _fail(str(e))
    if compile_only:
        total = time.time() - start
        print(f"[RUN] PASS ({total:.2f}s)", flush=True)
        return RunResult(passed=True, execution_time=total, work_dir=work_dir)

    if save_data and data_dir is None and (work_dir / "data" / "snapshot.json").exists():
        return _fail("save_data would overwrite a prepared snapshot. Use a fresh build directory.")

    staging = None
    if dump_actuals is not None:
        try:
            saved = work_dir / "data"
            _check_dump_location(Path(dump_actuals), saved)
            # Capture skips the reference function. Never pair new inputs with an old out/.
            if save_data and data_dir is None and any((saved / sub).exists() for sub in ("in", "out")):
                return _fail("save_data would overwrite saved data. Supply golden_data or use a fresh build.")
            staging = _begin_dump(Path(dump_actuals), tensor_specs, stack)
        except (OSError, ValueError) as e:
            return _fail(str(e))

    device_dispatch = (
        prepare_device_dispatch(compiled, cfg)
        if prepare_device_dispatch is not None and not prepare_only
        else None
    )

    # A data_dir saved by a program with no golden_fn holds in/ but no out/.
    # Replaying it reuses the inputs; there is simply nothing to validate.
    inputs_only_replay = (
        data_dir is not None
        and golden_fn is None
        and not (data_dir / "out").is_dir()
    )
    if inputs_only_replay:
        print("[RUN]   golden_data has no out/: reusing inputs only", flush=True)

    try:
        with _Stage("generate inputs"):
            tensors, scalar_specs_eff = _prepare_inputs(
                specs, tensor_specs, scalar_specs, data_dir, work_dir, save_data,
                require_outputs=not inputs_only_replay,
            )
            if prepare_only and data_dir is None:
                for spec in tensor_specs:
                    if spec.is_input:
                        _check_tensor(work_dir / "data" / "in", spec, tensors[spec.name], spec.shape)
            _validate_initial_inputs(tensor_specs, tensors)
    except ValueError as e:
        return _fail(str(e))

    golden_outputs: dict[str, torch.Tensor] | None = None
    if dump_actuals is None and not inputs_only_replay and (golden_fn is not None or golden_data is not None):
        try:
            golden_outputs = _compute_golden(
                specs, tensor_specs, scalar_specs_eff, tensors,
                work_dir, data_dir, golden_fn, save_data,
            )
            if prepare_only and data_dir is None:
                for spec in tensor_specs:
                    if spec.is_output:
                        _check_tensor(work_dir / "data" / "out", spec, golden_outputs[spec.name], spec.shape)
        except _InvalidTensor as e:
            return _fail(str(e))

    if prepare_only:
        _build_chip_binaries_off_card(work_dir, cfg.platform)
        # Cached scalars may come from a temporary ABI conversion that
        # disappears when the caller exits. Persist the effective values.
        inputs = {s.name: tensors[s.name] for s in tensor_specs if s.is_input}
        inputs.update({name: spec.value for name, spec in scalar_specs_eff.items()})
        try:
            _save_prepared_snapshot(work_dir, inputs, golden_outputs)
        except OSError as e:
            return _fail(f"Cannot publish replay snapshot under {work_dir}: {e}")
        total = time.time() - start
        saved = "inputs and golden" if golden_outputs is not None else "inputs"
        print(f"[RUN] work_dir: {work_dir}", flush=True)
        print(
            f"[RUN] PASS ({total:.2f}s, prepare only: compile, kernels, {saved} saved, no device dispatch)",
            flush=True,
        )
        return RunResult(passed=True, execution_time=total, work_dir=work_dir)

    benchmark_enabled = device_dispatch is None and _bench_enabled()
    stepped = sorted(n for n, s in scalar_specs_eff.items() if s.has_benchmark_step)
    if benchmark_enabled and runtime_dir is not None and stepped:
        print(
            "[RUN]   benchmark skipped: runtime_dir replay cannot prove stepped "
            f"scalar(s) {stepped} reach the kernel; recompile to benchmark",
            flush=True,
        )
        benchmark_enabled = False

    dump_outputs = None
    if staging is not None:
        try:
            replay = _replay_metadata(data_dir, scalar_specs_eff) if data_dir is not None else None
        except (ValueError, OSError) as e:
            return _fail(f"Cannot identify replay snapshot: {e}")

        def stage_outputs(values: dict[str, torch.Tensor]) -> None:
            # Save the first dispatch before a later iteration mutates InOuts.
            _save_tensors(staging, {s.name: values[s.name] for s in tensor_specs if s.is_output})
            schema = {
                s.name: dict(direction=s.direction, shape=list(values[s.name].shape), dtype=str(s.dtype))
                for s in tensor_specs
            }
            for spec in tensor_specs:
                if spec.is_output:
                    with (staging / f"{spec.name}.pt").open("rb") as stream:
                        schema[spec.name]["sha256"] = _output_sha256(stream)
            (staging / "outputs.json").write_text(json.dumps(dict(tensors=schema, replay=replay)))

        dump_outputs = stage_outputs

    def _pass(bench: Any) -> RunResult:
        if staging is not None:
            # Publish only once all requested dispatches have succeeded.
            for path in staging.glob("*.pt"):
                path.replace(staging.parent / path.name)
            (staging / "outputs.json").replace(staging.parent / "outputs.json")
            print(f"[RUN] dump actuals -> {dump_actuals}", flush=True)
            skip_note = (
                f", validation deferred: actuals dumped to {dump_actuals}"
                if data_dir is not None and not inputs_only_replay
                else ", validation skipped: capture has no saved reference"
            )
        elif inputs_only_replay:
            skip_note = ", validation skipped: golden_data has no out/"
        elif golden_outputs is None:
            skip_note = ", validation skipped: no golden_fn or golden_data"
        else:
            skip_note = ""
        total = time.time() - start
        print(f"[RUN] PASS ({total:.2f}s{skip_note})", flush=True)
        return RunResult(
            passed=True, execution_time=total, work_dir=work_dir, bench=bench,
            tensors=tensors if return_tensors else None,
        )

    # Prepared-worker path: keep resident specs device-resident and bind any
    # named Host windows before dispatch, across the correctness dispatches and
    # any benchmark rounds (validation + benchmark are handled inside; return
    # early). A Host-window entry needs the prepared worker even with no
    # resident specs because the one-shot dispatch cannot bind window sources.
    if device_dispatch is None and (any(s.is_resident for s in tensor_specs) or window_sources is not None):
        if window_sources is not None and not _is_l3(compiled):
            return _fail("window_sources require an L3 distributed program")
        with _Stage("runtime"):
            try:
                bench = _run_l3_resident(
                    compiled, specs, tensors, scalar_specs_eff,
                    cfg, golden_outputs, rtol, atol, compare_fn,
                    benchmark_enabled=benchmark_enabled,
                    window_sources=window_sources,
                    window_memory_source=window_memory_source,
                    persistent=persistent,
                    reset_persistent_windows=reset_persistent_windows,
                    readback_outputs=return_tensors,
                    dump_outputs=dump_outputs,
                )
            except (AssertionError, ValueError) as e:
                return _fail(str(e))
        return _pass(bench)

    with _Stage("runtime"):
        if device_dispatch is not None:
            device_dispatch(
                compiled, specs, tensors, scalar_specs_eff, cfg,
                readback_outputs=golden_outputs is not None or return_tensors or dump_outputs is not None,
                window_sources=window_sources,
                window_memory_source=window_memory_source,
                persistent=persistent, reset_persistent_windows=reset_persistent_windows,
            )
        else:
            _dispatch(compiled, specs, tensors, scalar_specs_eff, cfg)

    # Validate the dedicated correctness dispatch before benchmark launches
    # mutate output or inout tensors in place.
    if dump_outputs is not None:
        dump_outputs(tensors)
    elif golden_outputs is not None:
        try:
            _validate(
                tensor_specs, tensors, golden_outputs,
                rtol, atol, compare_fn, scalar_specs_eff,
            )
        except AssertionError as e:
            return _fail(str(e))

    # Benchmark (L2 via _run_benchmark, non-resident L3 via _run_benchmark_l3).
    # Runs only after the correctness dispatch has been validated, for a fresh
    # compile and a runtime-dir replay alike. Entirely env-gated via
    # PYPTO_BENCH=1 (opt-in performance measurement).
    bench = None
    if benchmark_enabled:
        rounds, warmup = _bench_loop_sizes()
        run_bench = _run_benchmark_l3 if _is_l3(compiled) else _run_benchmark
        bench = run_bench(
            compiled, specs, tensors, scalar_specs_eff, cfg, rounds, warmup,
        )
    return _pass(bench)


def _program_entry(
    fn: Any, specs: list[TensorSpec | ScalarSpec]
) -> tuple[Callable[[Any, Any], Any], None, str]:
    """``(compile_step, prologue, label)`` for a ``@pl.program`` class / ``ir.Program``."""
    del specs  # the program path derives everything from the compiled artifact

    def _compile(cfg: Any, _state: Any) -> Any:
        from pypto import ir

        # compile_kwargs() forwards both target axes to the L2/L3 compiler.
        return ir.compile(fn, **cfg.compile_kwargs())

    return _compile, None, "Program compile"


def _has_distributed_param(fn: Any) -> bool:
    """Return whether ``fn`` declares any external ``DistributedTensor`` parameter."""
    func = getattr(fn, "_func", fn)
    if not callable(func):
        return False
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    try:
        from pypto.language.distributed.typing import DistributedTensor  # noqa: PLC0415
    except ImportError:
        return False
    for param in sig.parameters.values():
        ann = param.annotation
        if ann is inspect.Parameter.empty:
            continue
        inner = getattr(ann, "inner", ann)
        if isinstance(inner, DistributedTensor) or inner is DistributedTensor:
            return True
    return False


def _jit_entry(
    fn: Any, specs: list[TensorSpec | ScalarSpec]
) -> tuple[
    Callable[[Any, Any], Any],
    Callable[[list[ScalarSpec], Path | None], Any],
    str,
]:
    """``(compile_step, prologue, label)`` for a ``@pl.jit`` callable.

    The prologue resolves the scalar values the specialization key needs and
    hands them to the compile step.
    """

    def _prologue(
        scalar_specs: list[ScalarSpec], data_dir: Path | None
    ) -> dict[str, ScalarSpec]:
        compile_scalars = _effective_scalar_specs(scalar_specs, data_dir)
        # A stepped scalar must survive specialization as a runtime parameter;
        # a literal-specialized one would bake dispatch 0's value into the code.
        _reject_stepped(
            scalar_specs,
            "ScalarSpec benchmark_step requires compile_runtime=True",
            only_specialized=True,
        )
        return compile_scalars

    def _compile(cfg: Any, compile_scalars: dict[str, ScalarSpec]) -> Any:
        scalar_specs = [s for s in specs if isinstance(s, ScalarSpec)]
        if any(spec.compile_runtime for spec in scalar_specs) or _has_distributed_param(fn):
            import pypto.language as pl

            # pl.RUNTIME and external DistributedTensor parameters require
            # annotation-driven signature compilation: omit every tensor sample
            # and provide all scalar parameters by name. Unmarked scalars retain
            # their literal specialization semantics.
            scalar_compile_args = {
                spec.name: (
                    pl.RUNTIME
                    if spec.compile_runtime
                    else compile_scalars[spec.name].to_python()
                )
                for spec in scalar_specs
            }
            return fn.compile(config=cfg, **scalar_compile_args)
        # Dummy args carry shape/dtype and scalar values into the specialization
        # key; real tensors of the same shape hit the same JIT cache entry at
        # dispatch.
        dummy_args = [
            compile_scalars[spec.name].to_python()
            if isinstance(spec, ScalarSpec)
            else torch.empty(spec.upload_shape if spec.upload_shape is not None else spec.shape, dtype=spec.dtype)
            for spec in specs
        ]
        return fn.compile(*dummy_args, config=cfg)

    return _compile, _prologue, "JIT compile"


def run(
    fn: Any,
    specs: list[TensorSpec | ScalarSpec],
    golden_fn: Callable | None = None,
    golden_data: str | None = None,
    config: Any | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    compare_fn: dict[str, Callable] | None = None,
    compile_only: bool = False,
    runtime_dir: str | None = None,
    save_data: bool = False,
    a5_default_runtime: str | None = None,
    window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
    window_memory_source: str = "host",
    persistent: bool = False,
    reset_persistent_windows: bool | None = None,
    return_tensors: bool = False,
    prepare_only: bool = False,
) -> RunResult:
    """Compile *fn*, run it on device, and validate against golden.

    Accepts either kernel form. A ``@pl.jit`` callable exposes ``compile`` and
    is specialized through ``JITFunction.compile``; a ``@pl.program`` class or
    an ``ir.Program`` goes straight to :func:`pypto.ir.compile`. The compile
    step is the only difference; both read the same *config*.

    Args:
        fn: ``@pl.jit`` callable, ``@pl.program`` class, or ``ir.Program``.
        a5_default_runtime: Runtime used for fresh A5/A5sim compiles of this entry.
            An explicit PassContext or PYPTO_LIB_A5_RUNTIME overrides this default.
            When omitted, PyPTO selects its usual runtime.
        specs: :class:`TensorSpec` / :class:`ScalarSpec` list in *fn*'s
            parameter order. A mismatched order is rejected, never reordered.
        golden_fn: ``golden_fn(values)`` that fills outputs in-place; *values*
            maps spec name to tensor clone or Python scalar. Ignored when
            *golden_data* is set; if neither is given, validation is skipped.
        golden_data: Directory with ``in/{name}.pt`` and ``out/{name}.pt``;
            loads inputs and expected outputs (read-only). Takes precedence
            over *golden_fn*. With *golden_fn* None, a directory without
            ``out/`` replays the inputs alone and validation is skipped.
        config: Every setting for both phases, in one dict of
            :class:`pypto.runtime.RunConfig` keyword arguments — ``backend_type``,
            ``execution_mode``,
            ``device_id``, ``enable_chip_swimlane``, ``dump_passes``,
            ``distributed_config``, the ``ring_*`` overrides, ... Target fields
            accept chip strings (``"a2a3"`` / ``"a5"``) and simulator booleans
            as well as PyPTO enums. A ready
            ``RunConfig`` is accepted too. PyPTO reads the compile half off
            it via ``compile_kwargs()`` and the dispatch half via
            ``run_options()`` / ``dfx_options()``, so nothing is restated per
            phase and no key has to be filed under a phase by the caller. An unknown key
            is ``RunConfig``'s own ``TypeError`` naming it. The one key that is
            not a ``RunConfig`` field is the harness's ``log_level`` — the
            PyPTO runtime log threshold (``debug``, ``v0``..``v9``, ``info``,
            ``warn``, ``error``, ``null``), see
            :func:`pypto.runtime.log_config.configure_log`.
        rtol, atol: Golden comparison tolerances.
        compare_fn: Per-output-name overrides for ``torch.allclose``; see
            :func:`golden.validation.validate_golden`.
        compile_only: Stop after code generation; skip execute and validate.
        prepare_only: Off-card preparation for a later short on-card replay.
            Compiles and builds kernel binaries without dispatching to a device.
            Saves inputs to ``{work_dir}/data/in`` and any computed or supplied
            reference outputs to ``{work_dir}/data/out``. Without a reference,
            the snapshot contains only inputs. The returned
            :attr:`RunResult.work_dir` is what to pass as *runtime_dir* with
            ``golden_data="{work_dir}/data"``. Incompatible with
            *compile_only* and *runtime_dir*.
        runtime_dir: Pre-compiled ``build_output/`` directory to reuse. Skips
            compile and invalidates cached ``.so``/``.bin`` so cpp edits
            rebuild; the compile-side config is ignored and *compile_only* is
            rejected. ``PYPTO_BENCH`` benchmarks the replayed build.
        save_data: When True, persist generated inputs to
            ``{work_dir}/data/in/`` and golden outputs to
            ``{work_dir}/data/out/`` for later replay via *golden_data*.
            Defaults to False, skipping the on-disk ``.pt`` snapshot;
            validation still runs against the in-memory golden. Enable it
            when you need to replay the exact inputs/outputs later.
        window_sources: Named Host windows mapped to per-domain-rank binary
            files or contiguous CPU tensors, bound when the prepared L3 worker
            creates each Host domain. Requires an L3 program and routes the run
            through ``DistributedCompiledProgram.prepare()`` even without
            resident specs. The caller owns the sources' lifetime; keep them
            open for the duration of this call.
        persistent: Retain the prepared worker's CommDomains across dispatches
            (``prepare(persistent=True)``). Requires an artifact built by a
            PyPTO version that supports the domain-provider hook.
        reset_persistent_windows: Restore retained communication windows to zero
            before every reuse. ``None`` keeps the runtime default; pass
            ``False`` only when the kernels clear all reused window state
            themselves.
        return_tensors: Include the host input/output buffers in
            :attr:`RunResult.tensors` so callers can run their own post-checks
            (e.g. finite-output smoke checks) without a golden.

    Returns:
        :class:`RunResult`.
    """
    # A JITFunction exposes compile(); a @pl.program class evaluates to an
    # ir.Program, which does not.
    entry = _jit_entry if callable(getattr(fn, "compile", None)) else _program_entry
    compile_step, prologue, compile_label = entry(fn, specs)
    preparation = nullcontext()
    # Offline replay and preparation do not consume device CI slots.
    count = os.environ.get("PYPTO_CI_DEVICE_COUNT")
    if count and not prepare_only and not os.environ.get(_VALIDATE_DUMP_ENV):
        from ci_device import prepare_dispatch

        preparation = prepare_dispatch(int(count))
    with _log_level_scope(config), preparation as prepare_device_dispatch, ExitStack() as stack:
        return _run_pipeline(
            specs,
            stack=stack,
            compile_step=compile_step,
            compile_label=compile_label,
            prologue=prologue,
            golden_fn=golden_fn,
            golden_data=golden_data,
            config=config,
            rtol=rtol,
            atol=atol,
            compare_fn=compare_fn,
            compile_only=compile_only,
            prepare_only=prepare_only,
            runtime_dir=runtime_dir,
            save_data=save_data,
            a5_default_runtime=a5_default_runtime,
            window_sources=window_sources,
            window_memory_source=window_memory_source,
            persistent=persistent,
            reset_persistent_windows=reset_persistent_windows,
            return_tensors=return_tensors,
            prepare_device_dispatch=prepare_device_dispatch,
        )
