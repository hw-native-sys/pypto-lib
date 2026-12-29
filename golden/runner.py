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
import bisect
import ctypes
import hashlib
import inspect
import math
import mmap
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import zipfile
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Set
from concurrent.futures import ThreadPoolExecutor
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


def _host_io_workers(task_count: int) -> int:
    return max(1, min(_MAX_HOST_IO_WORKERS, os.cpu_count() or 1, task_count))


def _map_parallel(fn: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
    if len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=_host_io_workers(len(items))) as pool:
        return list(pool.map(fn, items))


def _save_one_tensor(dest_dir: Path, name: str, tensor: torch.Tensor) -> None:
    """Atomically write ``dest_dir/{name}.pt`` without truncating a mapped inode."""
    fd, tmp = tempfile.mkstemp(dir=dest_dir, prefix=f".{name}.", suffix=".pt.tmp")
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(tensor, fh)
        os.replace(tmp_path, dest_dir / f"{name}.pt")
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _save_tensors(dest_dir: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Save a ``{name: tensor}`` dict as ``dest_dir/{name}.pt``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    _map_parallel(lambda pair: _save_one_tensor(dest_dir, pair[0], pair[1]), list(tensors.items()))


_MMAP_LOAD_MIN_BYTES = 1 << 20
_SHARE_CHUNK_BYTES = 64 << 20
_SHARE_WAVE_BYTES = 2 << 30
_PARALLEL_SHARE_THRESHOLD_BYTES = 16 << 20
_MAX_HOST_IO_WORKERS = 32
_MAX_RESIDENT_UPLOAD_WORKERS = 8


class _ReplayInputs:
    """Per-run file mappings. Only the upload worker may see the read-only tensors."""

    def __init__(self) -> None:
        self.mapped: set[str] = set()
        self.readonly: dict[str, torch.Tensor] = {}


def _proc_writable_shared_vmas() -> list[tuple[int, int]] | None:
    """Return merged ``(start, end)`` intervals mapped ``rw?s`` in ``/proc/self/maps``."""
    try:
        lines = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    merged: list[tuple[int, int]] = []
    for line in lines:
        parts = line.split(None, 2)
        if len(parts) < 2 or "w" not in parts[1] or "s" not in parts[1]:
            continue
        lo_s, _, hi_s = parts[0].partition("-")
        try:
            lo, hi = int(lo_s, 16), int(hi_s, 16)
        except ValueError:
            continue
        if merged and merged[-1][1] == lo:
            merged[-1] = (merged[-1][0], hi)
        else:
            merged.append((lo, hi))
    return merged


def _vmas_cover_range(vmas: list[tuple[int, int]] | None, start: int, nbytes: int) -> bool:
    if not vmas or nbytes <= 0:
        return False
    idx = bisect.bisect_right(vmas, (start, sys.maxsize)) - 1
    return idx >= 0 and vmas[idx][0] <= start and start + nbytes <= vmas[idx][1]


def _init_libc_fn(name: str, argtypes: tuple[Any, ...]) -> Callable[..., int] | None:
    if not hasattr(mmap, "PAGESIZE"):
        return None
    try:
        fn = getattr(ctypes.CDLL(None), name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int
        return fn
    except (AttributeError, OSError):
        return None


_LIBC_MADVISE = (
    _init_libc_fn("madvise", (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int))
    if hasattr(mmap, "MADV_WILLNEED")
    else None
)
_LIBC_MINCORE = _init_libc_fn("mincore", (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p))


def _madvise_willneed(ptr: int, nbytes: int) -> None:
    if _LIBC_MADVISE is not None and ptr > 0 and nbytes > 0:
        aligned = (ptr // mmap.PAGESIZE) * mmap.PAGESIZE
        _LIBC_MADVISE(aligned, (ptr + nbytes) - aligned, mmap.MADV_WILLNEED)


def _cold_file_chunks(path: Path) -> list[tuple[Path, int, int]]:
    """Return ``(path, offset, length)`` chunks whose pages are not resident in OS page cache."""
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size < _MMAP_LOAD_MIN_BYTES:
        return []
    chunks = [
        (path, off, min(_SHARE_CHUNK_BYTES, size - off))
        for off in range(0, size, _SHARE_CHUNK_BYTES)
    ]
    if _LIBC_MINCORE is None or not hasattr(mmap, "MAP_SHARED") or not hasattr(mmap, "PROT_READ"):
        return chunks
    ps = mmap.PAGESIZE
    vec = torch.empty((size + ps - 1) // ps, dtype=torch.uint8)
    try:
        with path.open("rb") as fh, mmap.mmap(fh.fileno(), size, mmap.MAP_SHARED, mmap.PROT_READ) as mm:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                ptr = int(torch.frombuffer(memoryview(mm), dtype=torch.uint8, count=1).data_ptr())
            if _LIBC_MINCORE(ptr, size, int(vec.data_ptr())) != 0:
                return chunks
    except OSError:
        return chunks
    resident = (vec & 1) != 0
    if bool(resident.all().item()):
        return []
    return [
        (p, off, length)
        for p, off, length in chunks
        if not bool(resident[off // ps : (off + length + ps - 1) // ps].all().item())
    ]


def prewarm_golden_data(data_dir: str | Path) -> int:
    """Populate OS page cache on CPU for any cold ``.pt`` files under *data_dir*."""
    root = Path(data_dir)
    if not root.is_dir():
        raise ValueError(f"golden_data directory does not exist: {root}")
    candidates: list[Path] = []
    seen: set[Path] = set()
    for scan_dir in (root / "in", root / "out", root):
        if not scan_dir.is_dir():
            continue
        for entry in sorted(scan_dir.iterdir()):
            if entry.is_file() and (entry.suffix == ".pt" or entry.name.startswith("window-")):
                resolved = entry.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    candidates.append(entry)
    cold_chunks = [c for group in _map_parallel(_cold_file_chunks, candidates) for c in group]
    if not cold_chunks:
        return 0

    def _read_cold_chunk(item: tuple[Path, int, int]) -> int:
        p, off, length = item
        fd = os.open(p, os.O_RDONLY)
        try:
            os.pread(fd, length, off)
        finally:
            os.close(fd)
        return length

    t0 = time.perf_counter()
    warmed = sum(_map_parallel(_read_cold_chunk, cold_chunks))
    print(
        f"[RUN] prewarmed {warmed / (1 << 30):.2f} GiB across {len(cold_chunks)} cold chunk(s) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return warmed


def _readonly_host_tensor_cls() -> Any | None:
    try:
        from pypto.runtime.distributed_runner import ReadOnlyHostTensor  # noqa: PLC0415
    except ImportError:
        return None
    return ReadOnlyHostTensor


def _snapshot_payload(fh: BinaryIO) -> tuple[int, int] | None:
    """Return the offset and size of a single uncompressed, native-endian storage."""
    if os.fstat(fh.fileno()).st_size < _MMAP_LOAD_MIN_BYTES:
        return None
    with zipfile.ZipFile(fh) as archive:
        records = [info for info in archive.infolist() if not info.is_dir()]
        orders = [info for info in records if info.filename.endswith("/byteorder")]
        if len(orders) != 1 or archive.read(orders[0]) != sys.byteorder.encode("ascii"):
            return None
        entries = [info for info in records if "/data/" in info.filename]
        if len(entries) != 1 or entries[0].compress_type != zipfile.ZIP_STORED:
            return None
        info = entries[0]
    fh.seek(info.header_offset)
    header = fh.read(30)
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        return None
    name_len = int.from_bytes(header[26:28], "little")
    extra_len = int.from_bytes(header[28:30], "little")
    offset = info.header_offset + len(header) + name_len + extra_len
    return offset, info.file_size


def _matches_payload(value: torch.Tensor, offset: int, size: int) -> bool:
    return (
        value.device.type == "cpu"
        and value.is_contiguous()
        and not value.is_conj()
        and not value.is_neg()
        and value.storage_offset() == 0
        and value.nbytes == size
        and size >= _MMAP_LOAD_MIN_BYTES
        and offset % value.element_size() == 0
    )


def _readonly_upload(fh: BinaryIO, value: torch.Tensor, offset: int, size: int) -> torch.Tensor | None:
    """The buffer protocol keeps the mapping alive for the lifetime of the tensor."""
    if _readonly_host_tensor_cls() is None:
        return None
    try:
        mm = mmap.mmap(fh.fileno(), offset + size, mmap.MAP_SHARED, mmap.PROT_READ)
    except (OSError, ValueError):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(mm, dtype=value.dtype, count=value.numel(), offset=offset).reshape(value.shape)


@dataclass
class _ReplayInput:
    value: torch.Tensor
    mapped: bool = False
    upload: torch.Tensor | None = None
    read_offset: int | None = None


def _load_replay_input(fh: BinaryIO, *, materialize: bool, readonly: bool) -> _ReplayInput:
    """Resolve the logical input and optional upload from the same open snapshot file."""
    fd_path = Path(f"/proc/self/fd/{fh.fileno()}")
    eligible = (
        hasattr(mmap, "MAP_PRIVATE")
        and torch.serialization.get_default_mmap_options() == mmap.MAP_PRIVATE
        and fd_path.exists()
        and (not materialize or hasattr(os, "preadv"))
    )
    try:
        payload = _snapshot_payload(fh) if eligible else None
        if payload is not None:
            value = torch.load(fd_path, weights_only=True, mmap=True)
            if _matches_payload(value, *payload):
                upload = _readonly_upload(fh, value, *payload) if readonly else None
                # A private mapping over sealed storage stays independent of future snapshot writes.
                if materialize and (upload is None or not _is_sealed(fh)):
                    target = torch.empty_like(value, requires_grad=value.requires_grad)
                    return _ReplayInput(target, upload=upload, read_offset=payload[0])
                return _ReplayInput(value, mapped=True, upload=upload)
    except (OSError, RuntimeError, zipfile.BadZipFile, NotImplementedError):
        pass
    fh.seek(0)
    return _ReplayInput(torch.load(fh, weights_only=True))


def _read_snapshot_chunk(item: tuple[BinaryIO, int, memoryview]) -> None:
    """Fill an independent destination range without changing the shared file position."""
    fh, offset, dst = item
    with dst:
        pos = 0
        while pos < len(dst):
            n = os.preadv(fh.fileno(), [dst[pos:]], offset + pos)
            if not n:
                raise OSError(f"Unexpected EOF reading {fh.name} at byte {offset + pos}")
            pos += n


def _is_sealed(fh: BinaryIO) -> bool:
    if not hasattr(os, "memfd_create"):
        return False
    import fcntl

    required = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK
    try:
        return fcntl.fcntl(fh, fcntl.F_GET_SEALS) & required == required
    except OSError:
        return False


def _stage_chunk(item: tuple[BinaryIO, int, int, int]) -> None:
    source, fd, offset, length = item
    with mmap.mmap(fd, length, offset=offset) as target:
        _read_snapshot_chunk((source, offset, memoryview(target)))


@contextmanager
def _sealed_input(target: Path, live: ExitStack) -> Iterator[BinaryIO]:
    """Publish the completed file read-only and keep its descriptor in the submitter."""
    import fcntl

    fd = os.memfd_create("golden", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    live.callback(os.close, fd)
    with os.fdopen(fd, "wb", closefd=False) as stream:
        yield stream
    seals = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
    fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
    target.symlink_to(f"/proc/{os.getpid()}/fd/{fd}")


@contextmanager
def stage_golden_data(data_dir: str | Path, *, temp_dir: str | Path | None = None) -> Iterator[Path]:
    """Stage a frozen snapshot in sealed Linux shared memory before device allocation.

    Keep the context open until all consumers have finished. Consumers must be
    able to open the producer's /proc/<pid>/fd entries on the same host.
    Set temp_dir to place the temporary links in a shared working directory.
    """
    if not hasattr(os, "memfd_create") or not hasattr(os, "preadv"):
        raise RuntimeError("staging golden data requires Linux memfd and preadv")
    root = Path(data_dir)
    if not (root / "in").is_dir():
        raise ValueError(f"golden_data input directory does not exist: {root / 'in'}")
    # Remove the links before allowing any of their descriptor numbers to be reused.
    with ExitStack() as live, tempfile.TemporaryDirectory(prefix="golden-stage-", dir=temp_dir) as tmp:
        dest = Path(tmp)
        for subdir in ("in", "out"):
            if not (root / subdir).is_dir():
                continue
            (dest / subdir).mkdir()
            paths = sorted((root / subdir).glob("*.pt"))
            for start in range(0, len(paths), _MAX_HOST_IO_WORKERS):
                with ExitStack() as sources:
                    pending = []
                    groups = []
                    for path in paths[start : start + _MAX_HOST_IO_WORKERS]:
                        source = sources.enter_context(path.open("rb"))
                        stamp = os.fstat(source.fileno())
                        size = stamp.st_size
                        target = sources.enter_context(_sealed_input(dest / subdir / path.name, live))
                        fd = target.fileno()
                        os.posix_fallocate(fd, 0, size)
                        pending.append((source, stamp))
                        groups.append([
                            (source, fd, off, min(_SHARE_CHUNK_BYTES, size - off))
                            for off in range(0, size, _SHARE_CHUNK_BYTES)
                        ])
                    _map_parallel(_stage_chunk, _interleave_chunks(groups))
                    for source, stamp in pending:
                        current = os.fstat(source.fileno())
                        if (current.st_size, current.st_mtime_ns) != (stamp.st_size, stamp.st_mtime_ns):
                            raise OSError(f"Snapshot changed during staging: {source.name}")
        yield dest


def _load_replay_inputs(
    directory: Path, specs: list[TensorSpec], replay: _ReplayInputs | None, materialize: bool,
) -> dict[str, torch.Tensor]:
    tensors = {}
    # Bound the number of pinned files independently of the number of storage chunks.
    for start in range(0, len(specs), _MAX_HOST_IO_WORKERS):
        batch = specs[start : start + _MAX_HOST_IO_WORKERS]
        with ExitStack() as files:
            opened = {s.name: files.enter_context((directory / f"{s.name}.pt").open("rb")) for s in batch}

            def load(spec: TensorSpec) -> _ReplayInput:
                return _load_replay_input(
                    opened[spec.name], materialize=materialize,
                    readonly=replay is not None and spec.is_resident and not spec.is_output,
                )

            workers = _host_io_workers(_MAX_HOST_IO_WORKERS if materialize else len(batch))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                groups = []
                for spec, item in zip(batch, pool.map(load, batch), strict=True):
                    name = spec.name
                    tensors[name] = item.value
                    if replay is not None:
                        if item.mapped:
                            replay.mapped.add(name)
                        if item.upload is not None:
                            replay.readonly[name] = item.upload
                    if item.read_offset is not None:
                        buf = memoryview(item.value.detach().reshape(-1).view(torch.uint8).numpy())
                        groups.append([
                            (opened[name], item.read_offset + off, buf[off : off + _SHARE_CHUNK_BYTES])
                            for off in range(0, len(buf), _SHARE_CHUNK_BYTES)
                        ])
                list(pool.map(_read_snapshot_chunk, _interleave_chunks(groups)))
    return tensors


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
    binary. Check each code contract and platform against the paths used by
    PyPTO. Onboard assembly may store the linked ELF only in the build cache.
    The runtime verifies the binary context and content before use. External,
    builtin and VPTO helper caches belong to the runtime.
    """
    stale: list[Path] = []
    compiler = None
    # L3 artifacts contain one complete chip build per next_levels/{rank}.
    bases = [work_dir]
    next_levels = work_dir / "next_levels"
    if next_levels.is_dir():
        bases += [d for d in sorted(next_levels.iterdir()) if d.is_dir()]
    for base in bases:
        sidecars: dict[Path, set[tuple[Path, ...]]] = {}
        config_path = base / "kernel_config.py"
        if config_path.is_file():
            from pypto.runtime import device_runner
            from pypto.runtime._artifact_sources import read_kernel_config

            options_id = getattr(device_runner, "_compile_options_identity", None)
            for kernel in read_kernel_config(config_path).KERNELS:
                source = Path(kernel["source"])
                expected = sidecars.setdefault(source.resolve(), set())
                if kernel.get("external") or kernel.get("builtin") or kernel.get("vpto_sources"):
                    # These never have source-adjacent binaries; their content
                    # and toolchain identity are checked by the runtime cache.
                    continue
                generated = device_runner._generated_code_key(kernel) is not None
                if not generated and options_id is None:
                    expected.add((source.with_suffix(".so"), source.with_suffix(".o")))
                    continue
                if compiler is None:
                    compiler = device_runner.KernelCompiler(platform=platform)
                stem = source.stem
                if generated:
                    stem += f"_{device_runner._generated_cache_identity(kernel)}"
                if options_id is not None:
                    stem += f"_options_{options_id(compiler, kernel['core_type'])}"
                if platform.endswith("sim"):
                    expected.add((source.with_name(stem + ".so"),))
                else:
                    # Only generated code reaches here. Its key excludes external include paths.
                    binary = device_runner._kernel_cache_file(base / "cache", kernel, platform, "", "", compiler)
                    expected.add((binary, source.with_name(stem + ".o")))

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


def _prepare_inputs(
    specs: list[TensorSpec | ScalarSpec],
    tensor_specs: list[TensorSpec],
    scalar_specs: list[ScalarSpec],
    data_dir: Path | None,
    work_dir: Path,
    save_data: bool = True,
    require_outputs: bool = True,
    *,
    replay: _ReplayInputs | None = None,
    return_tensors: bool = False,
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

    Raises ``ValueError`` on missing files or scalar dtype mismatch.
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
    inputs = [s for s in tensor_specs if s.is_input]

    tensors = _load_replay_inputs(data_dir / "in", inputs, replay, return_tensors)
    for spec in tensor_specs:
        if not spec.is_input:
            tensors[spec.name] = torch.zeros(spec.shape, dtype=spec.dtype)

    scalar_specs_eff = _effective_scalar_specs(scalar_specs, data_dir)

    return tensors, scalar_specs_eff


def _ordered_args(
    specs: list[TensorSpec | ScalarSpec],
    tensors: dict[str, torch.Tensor],
    scalar_specs_eff: dict[str, ScalarSpec],
    *,
    ctypes_scalars: bool,
    benchmark_dispatch_index: int | None = None,
    overrides: dict[str, Any] | None = None,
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


def _loop_stop(loop: ast.For) -> int | str | None:
    """Return the exclusive bound of a zero-based, unit-stride range."""
    it = loop.iter
    if loop.orelse or not isinstance(it, ast.Call):
        return None
    if not isinstance(it.func, ast.Name) or it.func.id != "range" or it.keywords:
        return None
    match it.args:
        case [stop] | [ast.Constant(value=0), stop] | [ast.Constant(value=0), stop, ast.Constant(value=1)]:
            if isinstance(stop, ast.Name):
                return stop.id
            if isinstance(stop, ast.Constant) and type(stop.value) is int and stop.value > 0:
                return stop.value
    return None


def _rank_domain_tokens(loop: ast.For, index: str) -> bool:
    """Recognize the external-window ordering tokens emitted for this rank."""
    match loop:
        case ast.For(
            target=ast.Name(id="__ref"),
            iter=ast.Call(func=func, args=[ast.Tuple(elts=refs)], keywords=[]),
            body=[token, ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id=args)))) as add],
            orelse=[],
        ):
            expected = f"__token = tensors['.domain_tokens'][__ref][{index}].tensor((1,), DataType.INT32)"
            return (
                index != "__ref"
                and ast.unparse(func) == "dict.fromkeys"
                and bool(refs)
                and all(isinstance(ref, ast.Name) and re.fullmatch(r"__ref_\d+", ref.id) for ref in refs)
                and ast.unparse(token) == expected
                and ast.unparse(add) == f"{args}.add_tensor(__token, TensorArgType.INOUT)"
            )
    return False


def _rank_tensor_arg(arg: ast.expr, index: str, shards: dict[str, str]) -> bool:
    """Check direct TaskArgs writes, including local windows and ordering tokens."""
    match arg:
        case ast.Call(func=ast.Name(id="make_tensor_arg"), args=[_, tensor]):
            return ast.unparse(tensor) in shards or (
                isinstance(tensor, ast.Subscript) and ast.unparse(tensor.slice) == index
            )
        case ast.Call(func=ast.Attribute(attr="tensor", value=ast.Subscript(
            value=ast.Attribute(attr="buffers", value=ast.Subscript(slice=rank))
        ))):
            return ast.unparse(rank) == index
    return False


def _rank_submissions(loop: ast.For, index: str, round_index: str | None, columns: dict[str, str]) -> int:
    """Count direct submissions with rank-local writable host arguments."""
    submits = 0
    # Map each local tensor to its expected argument (a view or a prepared wire).
    shards: dict[str, str] = {}
    for stmt in loop.body:
        match stmt:
            case ast.Assign(targets=[target], value=value) if isinstance(target, (ast.Name, ast.Subscript)):
                name = ast.unparse(target)
                shards.pop(name, None)
                if not isinstance(value, ast.Subscript):
                    continue
                key = value.slice
                axes = key.elts if isinstance(key, ast.Tuple) else [key]
                # The compiler can unroll the round axis to a literal. Both
                # [round, rank, ...] and [rank, ...] keep writes rank-local.
                if not axes:
                    continue
                first = axes[0]
                if (isinstance(first, ast.Name) and first.id == round_index) or (
                    isinstance(first, ast.Constant) and type(first.value) is int and first.value >= 0
                ):
                    axes = axes[1:]
                if axes and isinstance(axes[0], ast.Name) and axes[0].id == index:
                    shards[name] = name
            case ast.If(
                test=ast.Compare(left=ast.Name(id=col), ops=[ast.Is()], comparators=[ast.Constant(value=None)]),
                body=[ast.Assign(targets=[target], value=ast.Subscript(value=source, slice=key))],
                orelse=[ast.Assign(targets=[alias], value=view)],
            ):
                # prepare_rank_column returns (views, wires), both indexed by rank.
                name = ast.unparse(target)
                axis = key.elts[0] if isinstance(key, ast.Tuple) and key.elts else key
                if (
                    columns.get(col) != ast.unparse(source)
                    or ast.unparse(axis) != index
                    or ast.unparse(alias) != name
                    or ast.unparse(view) != f"{col}[0][{index}]"
                ):
                    return 0
                shards[name] = f"{col}[1][{index}] if {col} is not None else {name}"
            case ast.For() if _rank_domain_tokens(stmt, index):
                continue
            case ast.Expr(value=ast.Call(func=ast.Name(id="add_chip_tensor_arg"), args=args)):
                if len(args) < 4:
                    return 0
                arg = args[2]
                name = ast.unparse(arg.orelse if isinstance(arg, ast.IfExp) else arg)
                if ast.unparse(args[3]) != "TensorArgType.INPUT" and shards.get(name) != ast.unparse(arg):
                    return 0
            case ast.Expr(
                value=ast.Call(
                    func=ast.Name(id="_submit_chip"),
                    args=[ast.Name(id="orch"), _, _, _, ast.Name(id=worker)],
                )
            ) if worker == index:
                submits += 1
            case ast.Expr(value=ast.Call(func=ast.Attribute(attr="add_tensor"), args=args)):
                if len(args) != 2 or (
                    ast.unparse(args[1]) != "TensorArgType.INPUT" and not _rank_tensor_arg(args[0], index, shards)
                ):
                    return 0
            case ast.Expr(value=ast.Call(func=ast.Attribute())):
                continue
            case _:
                # A conditional reassignment can invalidate an earlier shard.
                return 0
    return submits


def _group_rank_loop(
    statements: list[ast.stmt], position: int, uses: Counter[str],
) -> ast.For | None:
    """Reduce the generated Group/fallback pair only when both submit the same rank arguments."""
    if position < 2 or position + 1 >= len(statements):
        return None
    match statements[position - 2:position + 2]:
        case [
            ast.Assign(targets=[ast.Name(id=workers)], value=bounds),
            ast.Assign(targets=[ast.Name(id=group)], value=ast.IfExp(
                test=ast.Call(func=ast.Name(id="_can_group_chip_dispatch"),
                              args=[ast.Name(id="orch"), ast.Name(id=source), ast.Name(id="tensors"), ast.Tuple()],
                              keywords=[]),
                body=ast.List(elts=[]), orelse=ast.Constant(value=None),
            )),
            ast.For(target=ast.Name(id=rank), iter=ast.Name(id=alias), body=[*bindings, branch], orelse=[]) as loop,
            ast.If(test=guard, body=[publish], orelse=[]),
        ] if source == alias == workers:
            pass
        case _:
            return None

    # No extra uses or rebindings of the range or accumulator are allowed.
    if uses[workers] != 4 or uses[group] != 5 or "list" in (workers, group, rank):
        return None
    match branch:
        case ast.If(
            test=condition,
            body=[ast.Expr(value=ast.Call(
                func=ast.Name(id="_submit_chip"),
                args=[ast.Name(id="orch"), chip, ast.Name(id=args), ast.Name(id="config"), ast.Name(id=worker)],
                keywords=[],
            )) as direct],
            orelse=[append],
        ) if worker == rank:
            pass
        case _:
            return None
    if (
        ast.unparse(condition) != f"{group} is None"
        or ast.unparse(append) != f"{group}.append(({args}, None))"
        or ast.unparse(guard) != f"{group} is not None"
        or ast.unparse(publish) != (
            f"_submit_chip_group(orch, {ast.unparse(chip)}, {group}, config, workers=list({workers}))"
        )
        or not any(ast.unparse(stmt) == f"{args} = TaskArgs()" for stmt in bindings)
    ):
        return None
    return ast.For(target=loop.target, iter=bounds, body=[*bindings, direct], orelse=[])


def _is_collective_schedule(path: Path, world_size: int) -> bool:
    """Prove every chip dispatch in the generated entry occurs once on every rank."""
    if world_size < 2:
        return False
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except (OSError, SyntaxError, ValueError):
        return False
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != "_alloc_intermediates"]
    if len(entries) != 1:
        return False
    entry = entries[0]
    names = [n for n in ast.walk(entry) if isinstance(n, ast.Name)]
    writes = Counter(n.id for n in names if isinstance(n.ctx, ast.Store))
    loop_writes = Counter(
        n.target.id for n in ast.walk(entry) if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
    )
    uses = Counter(n.id for n in names)
    if any(writes[name] for name in (
        "world_size", "range", "list", "_submit_chip", "_submit_chip_group",
        "_can_group_chip_dispatch", "_domain_provider", "orch",
    )):
        return False
    if any(n.id == "sub_ids" for n in names) or any(
        isinstance(n, (ast.Break, ast.Continue, ast.Return, ast.Try, ast.Raise, ast.NamedExpr))
        or isinstance(n, ast.Attribute)
        and n.attr.lstrip("_").startswith("submit")
        for n in ast.walk(entry)
    ):
        return False

    sizes = {"world_size"}
    columns: dict[str, str] = {}
    submits = 0

    groups = 0

    def collect(stmts: list[ast.stmt], round_index: str | None = None) -> None:
        nonlocal submits, groups
        for position, stmt in enumerate(stmts):
            match stmt:
                case ast.With(items=[ast.withitem(context_expr=ast.Call(func=func))]):
                    if ast.unparse(func) == "_domain_provider or orch.allocate_domain":
                        collect(stmt.body, round_index)
                case ast.Assign(targets=[ast.Name(id=target)], value=ast.Name(id=source)):
                    if source in sizes and writes[target] == 1:
                        sizes.add(target)
                case ast.Assign(targets=[ast.Name(id=target)], value=ast.IfExp(
                    body=ast.Call(func=ast.Name(id="prepare_rank_column"), args=[_, _, _, tensor, _]),
                    orelse=ast.Constant(value=None),
                )):
                    if writes[target] == 1:
                        columns[target] = ast.unparse(tensor)
                case ast.For(target=ast.Name(id=index)):
                    # Separate stages may reuse a rank name, but shadowing a
                    # live round or reassigning an index breaks the proof.
                    if index == round_index or writes[index] != loop_writes[index]:
                        continue
                    grouped = _group_rank_loop(stmts, position, uses) if isinstance(stmt.iter, ast.Name) else None
                    stop = _loop_stop(grouped or stmt)
                    full_world = stop == world_size or (isinstance(stop, str) and stop in sizes)
                    direct = _rank_submissions(grouped or stmt, index, round_index, columns) if full_world else 0
                    if direct:
                        submits += direct
                        if grouped is not None:
                            groups += 1
                    elif round_index is None and isinstance(stop, int):
                        # The static round count may equal world_size. Prove
                        # coverage at the inner loop that submits the work.
                        collect(stmt.body, index)

    # Window setup can have its own conditionals and loops. Only count direct,
    # unconditional submissions, then check that none were hidden elsewhere.
    collect(entry.body)
    return submits > 0 and submits == uses["_submit_chip"] and groups == uses["_submit_chip_group"]


_rank_start_lock = threading.RLock()


def _build_rank_start_adapter(host: Path, work_dir: Path) -> Path:
    """Link against the exact host library selected by Simpler, leaving it unchanged."""
    from simpler_setup.environment import PROJECT_ROOT

    common = PROJECT_ROOT / "src/common"
    sdk = Path(os.environ["ASCEND_HOME_PATH"])
    source = Path(__file__).with_name("rank_start.cpp")
    stamp = host.stat()
    key = hashlib.sha256(source.read_bytes())
    key.update(f"{host}:{stamp.st_mtime_ns}:{stamp.st_size}:{sdk}".encode())
    target = work_dir / f"libgolden_rank_start_{key.hexdigest()[:16]}.so"
    if target.is_file():
        return target
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        output = Path(tmp) / target.name
        flags = ["-std=c++17", "-shared", "-fPIC", "-O2"]
        headers = [f"-I{common}", f"-I{common / 'platform/include'}", f"-I{sdk / 'include'}"]
        libs = [f"-L{host.parent}", "-lhost_runtime", f"-L{sdk / 'lib64'}", "-lascendcl", "-ldl"]
        link = ["-Wl,-z,defs", f"-Wl,-rpath,{host.parent}"]
        subprocess.run(["g++", *flags, *headers, source, *libs, *link, "-o", output], check=True)
        output.replace(target)
    return target


def _a5_host_graph(compiled: Any, cfg: Any) -> bool:
    if getattr(cfg, "platform", None) != "a5":
        return False
    # PyPTO requires a single runtime across all CHIP callables.
    config = next(Path(compiled.output_dir).glob("next_levels/*/kernel_config.py"), None)
    return config is not None and _artifact_runtime(config) == "host_build_graph"


def _rank_start_supported(compiled: Any, cfg: Any) -> bool | None:
    """Check collective coverage only for runs using the HCCL stream barrier."""
    target = getattr(compiled, "_distributed_config", None)
    if target is None or getattr(cfg, "platform", None) not in ("a5", "a2a3") or len(target.device_ids) < 2:
        return None
    if _a5_host_graph(compiled, cfg):
        return None
    path = Path(compiled.output_dir) / "orchestration/host_orch.py"
    return _is_collective_schedule(path, len(target.device_ids))


@contextmanager
def _rank_start(compiled: Any, cfg: Any) -> Iterator[None]:
    """Select a gated host library only while constructing the participating workers."""
    supported = _rank_start_supported(compiled, cfg)
    if supported is None:
        yield
        return
    if not supported:
        print("[RUN] rank start gate skipped: no uniform all-rank dispatch", flush=True)
        yield
        return

    from pypto.runtime import distributed_runner

    target = compiled._distributed_config
    directory = Path(compiled.output_dir).resolve()
    # Simpler resolves the binaries inside Worker.init(). Interpose on this
    # program's local worker only, leaving the installed runtime untouched.
    with _rank_start_lock:
        original = distributed_runner._construct_worker
        owner = threading.get_ident()
        started = False

        def construct(dc, platform, runtime_name, *args, **kwargs):
            nonlocal started
            if dc is not target or threading.get_ident() != owner:
                return original(dc, platform, runtime_name, *args, **kwargs)
            # Prebuilt programs can provide their runtime only at worker construction.
            if platform == "a5" and runtime_name == "host_build_graph":
                started = True
                return original(dc, platform, runtime_name, *args, **kwargs)
            # Direct MPI starts its own processes outside the local worker.
            kwargs["use_direct_mpi"] = False
            worker = original(dc, platform, runtime_name, *args, **kwargs)

            def start(*start_args, **start_kwargs):
                nonlocal started
                del worker._start_hierarchical
                binaries = worker._l3_bins
                adapter = _build_rank_start_adapter(binaries.host_path, directory)
                worker._l3_bins = replace(binaries, host_path=adapter)
                worker._start_hierarchical(*start_args, **start_kwargs)
                # Simpler normally defers this until the first CommDomain.
                # Independent per-rank workloads need the same barrier.
                worker._ensure_comm_base()
                started = True
                print(
                    f"[RUN] rank start gate: HCCL stream release, {len(dc.device_ids)} ranks, {runtime_name}",
                    flush=True,
                )

            worker._start_hierarchical = start
            return worker

        distributed_runner._construct_worker = construct
        try:
            yield
            if not started:
                raise RuntimeError("Golden could not install the rank start gate on the distributed worker")
        finally:
            distributed_runner._construct_worker = original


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
    # Standalone replay can reach this path with only host-backed array
    # arguments. Their descriptors belong to a specific prepared worker.
    if _has_tensor_arrays(compiled):
        _run_l3_resident(
            compiled, specs, tensors, scalar_specs_eff, cfg, None, 0, 0, {},
            benchmark_enabled=False,
        )
        return
    ordered = _ordered_args(
        specs, tensors, scalar_specs_eff, ctypes_scalars=not _is_l3(compiled)
    )
    with _rank_start(compiled, cfg):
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


def _persistent_window_options(target: Callable, reset: bool | None) -> dict[str, bool]:
    """Retain L3 windows and forward an explicit reset policy only where supported."""
    options = {"persistent": True}
    if reset is None:
        return options
    params = inspect.signature(target).parameters
    if "reset_persistent_windows" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        options["reset_persistent_windows"] = reset
    elif reset:
        raise ValueError("This PyPTO runtime retains window contents and cannot reset them between dispatches")
    return options


def _checked_l3_samples(stats: Any, warmup: int) -> Any:
    """Check PyPTO's equal chunks against native run IDs before dropping warmup."""
    # A varying number of CHIP calls can still divide evenly, e.g. 1/2/3.
    # Every invocation in a proposed round must belong to one distinct run.
    rows = stats.rounds_dispatches
    seen = set()
    for row in rows:
        ids = set()
        for calls in row.values():
            for call in calls:
                # chip.group_read can appear first at depth zero and carry
                # the previous run's ID. Only chip.run identifies this dispatch.
                root = call.by_name().get("chip.run")
                match = root and re.search(r"(?:^|\s)run_id=([1-9]\d*)(?:\s|$)", root.attrs)
                if not match:
                    print("[RUN] benchmark skipped: missing chip.run run_id", flush=True)
                    return None
                ids.add(match[1])
        if len(ids) != 1 or seen.intersection(ids):
            break
        seen.update(ids)
    if stats.fallback_flattened or len(seen) != stats.rounds or len(rows) <= warmup:
        print("[RUN] benchmark skipped: dispatches do not align with L3 runs", flush=True)
        return None

    # Keep the public samples and the flat PID-major view on the same rounds.
    stats.warmup = warmup
    stats.rounds -= warmup
    del stats.host_wall_us[:warmup]
    del stats.device_wall_us[:warmup]
    del rows[:warmup]
    stats.invocations = [call for pid in rows[0] for row in rows for call in row[pid]]
    if stats.unstable_dispatch_slots:
        from pypto.runtime.bench import _has_unstable_slots

        stats.unstable_dispatch_slots = _has_unstable_slots(rows)
    return stats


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

    pre_share_outputs: dict[str, torch.Tensor] = {}
    if l3:
        # The forked workers read these buffers through the inherited mapping;
        # validation (already done) read the device outputs back from them.
        pre_share_outputs = {n: tensors[n] for n in _output_spec_names(specs) if n in tensors}
        _share_in_place(tensors, preserve_storage=set(pre_share_outputs))
    caller_output_views = {n: orig for n, orig in pre_share_outputs.items() if tensors.get(n) is not orig}
    del pre_share_outputs
    ordered = _ordered_args(specs, tensors, scalar_specs_eff, ctypes_scalars=not l3)
    # Benchmarks model serving's steady-state dispatch: retain CommDomains
    # across rounds and let kernels clear their own signal windows.
    persistent = _persistent_window_options(benchmark, reset=False) if l3 else {}
    # Include warmup in the parsed samples until we can verify the split.
    check_runs = l3 and _a5_host_graph(compiled, cfg)
    stats = None
    with _Stage("benchmark"), _rank_start(compiled, cfg):
        try:
            # The benchmark is a second, independent dispatch, so it takes the
            # same config as the correctness run — a program that sizes its
            # rings for one must size them for the other or it validates and
            # then deadlocks.
            stats = benchmark(
                compiled, ordered,
                rounds=rounds + warmup if check_runs else rounds,
                warmup=0 if check_runs else warmup,
                config=cfg,
                **persistent,
            )
        except RuntimeError as e:
            if not _benchmark_unavailable(e):
                raise
            print(f"[RUN]   benchmark unavailable: {e}", flush=True)
            stats = None
    _sync_caller_outputs(caller_output_views, tensors)
    if stats is not None and check_runs:
        stats = _checked_l3_samples(stats, warmup)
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
            _report_rank_spread(stats.per_rank("effective"), stats.rounds)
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
        _report_rank_spread(totals, stats.rounds)


def _report_rank_spread(totals: dict[int, list[float]], rounds: int) -> None:
    """Compare durations within each measured round, even when the slowest rank changes."""
    if len(totals) < 2 or not rounds or any(
        len(values) != rounds or not all(math.isfinite(t) and t > 0 for t in values)
        for values in totals.values()
    ):
        return
    gaps = sorted(max(row) - min(row) for row in zip(*totals.values(), strict=True))
    print(
        f"[RUN]   rank_duration_spread_us ({rounds} rounds) median={statistics.median(gaps):.2f} "
        f"p95={gaps[math.ceil(0.95 * rounds) - 1]:.2f} max={gaps[-1]:.2f}",
        flush=True,
    )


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


def _output_spec_names(specs: Sequence[TensorSpec | ScalarSpec]) -> set[str]:
    return {
        s.name for s in specs if isinstance(s, TensorSpec) and s.direction is not None and s.is_output
    }


def _covers_full_cpu_storage(tensor: torch.Tensor) -> bool:
    return (
        tensor.device.type == "cpu"
        and tensor.is_contiguous()
        and tensor._base is None
        and tensor.storage_offset() == 0
        and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    )


def _sync_caller_outputs(
    caller_outputs: Mapping[str, torch.Tensor],
    tensors: Mapping[str, torch.Tensor],
) -> None:
    if not caller_outputs:
        return
    caller_inf = torch.is_inference_mode_enabled()
    for name, orig in caller_outputs.items():
        cur = tensors.get(name)
        if cur is not None and cur is not orig:
            with torch.inference_mode(caller_inf or orig.is_inference()), torch.no_grad():
                orig.copy_(cur)


def _interleave_chunks(groups: list[list[Any]]) -> list[Any]:
    max_len = max((len(g) for g in groups), default=0)
    return [g[i] for i in range(max_len) for g in groups if i < len(g)]


def _share_in_place(
    tensors: dict[str, torch.Tensor],
    *,
    overrides: dict[str, torch.Tensor] | None = None,
    readonly: Set[str] = frozenset(),
    mapped: Set[str] = frozenset(),
    preserve_storage: Set[str] = frozenset(),
) -> None:
    """Stage each upload in its owning dictionary, releasing private copies wave by wave."""
    owners = dict.fromkeys(tensors, tensors)
    if overrides:
        owners.update(dict.fromkeys(overrides, overrides))
    pending_names: list[str] = []
    readonly_prefault: list[torch.Tensor] = []
    total_bytes = 0
    for name, owner in owners.items():
        t = owner[name]
        if t.device.type == "cpu" and t.is_contiguous():
            if name in readonly:
                if t.nbytes > 0:
                    readonly_prefault.append(t)
                continue
            if t.is_shared():
                continue
            # detach() and pre-existing views can alias a full tensor even with _base=None.
            # share_memory_ moves the storage for all aliases, set_ only moves one tensor.
            if name in preserve_storage and _covers_full_cpu_storage(t):
                t.share_memory_()
                continue
        pending_names.append(name)
        total_bytes += t.numel() * t.element_size()

    if not pending_names and not readonly_prefault:
        return
    if not readonly_prefault and total_bytes < _PARALLEL_SHARE_THRESHOLD_BYTES:
        for name in pending_names:
            orig = owners[name][name]
            src = orig.cpu() if orig.device.type != "cpu" else orig
            shared = (src if src.is_contiguous() else src.contiguous()).share_memory_()
            if shared is not orig:
                owners[name][name] = shared
        return

    caller_inf = torch.is_inference_mode_enabled()

    def _run_share_task(item: tuple[torch.Tensor | None, torch.Tensor, int, int]) -> None:
        dst_chunk, src_chunk, madv_ptr, madv_len = item
        if madv_len > 0:
            _madvise_willneed(madv_ptr, madv_len)
        with torch.inference_mode(caller_inf), torch.no_grad():
            if dst_chunk is None:
                _ = int(src_chunk.sum().item())
            else:
                dst_chunk.copy_(src_chunk)

    waves: list[list[str]] = []
    cur_wave: list[str] = []
    cur_bytes = 0
    for name in pending_names:
        item_bytes = owners[name][name].nbytes
        if cur_wave and cur_bytes + item_bytes > _SHARE_WAVE_BYTES:
            waves.append(cur_wave)
            cur_wave, cur_bytes = [], 0
        cur_wave.append(name)
        cur_bytes += item_bytes
    if cur_wave:
        waves.append(cur_wave)

    prefault_groups = [
        [
            (None, ro_u8[off:end:4096], base_ptr + off, end - off)
            for off in range(0, ro.nbytes, _SHARE_CHUNK_BYTES)
            for end in (min(off + _SHARE_CHUNK_BYTES, ro.nbytes),)
        ]
        for ro in readonly_prefault
        for ro_u8 in (ro.detach().reshape(-1).view(torch.uint8),)
        for base_ptr in (int(ro_u8.data_ptr()),)
    ]
    prefault_tasks = _interleave_chunks(prefault_groups)
    est_chunks = sum(
        max(1, (owners[n][n].nbytes + _SHARE_CHUNK_BYTES - 1) // _SHARE_CHUNK_BYTES)
        for n in pending_names
    ) + len(prefault_tasks)

    def _exec(
        tasks: list[tuple[torch.Tensor | None, torch.Tensor, int, int]],
        pool: ThreadPoolExecutor | None,
    ) -> None:
        if pool is None or len(tasks) <= 1:
            for task in tasks:
                _run_share_task(task)
        else:
            list(pool.map(_run_share_task, tasks))

    def _run_wave(wave: list[str], pool: ThreadPoolExecutor | None) -> None:
        wave_groups: list[list[tuple[torch.Tensor | None, torch.Tensor, int, int]]] = []
        commits: list[tuple[str, torch.Tensor, bool, torch.UntypedStorage, tuple[int, ...], torch.Tensor]] = []
        for name in wave:
            orig = owners[name][name]
            if orig.device.type == "cpu" and orig.is_contiguous() and orig.is_shared():
                continue
            is_cpu_contig = orig.device.type == "cpu" and orig.is_contiguous()
            rebind = _covers_full_cpu_storage(orig)
            src = orig if is_cpu_contig else orig.cpu().contiguous()
            is_mmap = is_cpu_contig and name in mapped
            nbytes = src.nbytes
            storage = torch.UntypedStorage._new_shared(max(1, nbytes))
            shape = tuple(src.shape)
            with torch.inference_mode(False):
                dst = torch.empty((0,), dtype=src.dtype).set_(storage, 0, shape)
                if nbytes > 0:
                    src_u8 = src.detach().reshape(-1).view(torch.uint8)
                    dst_u8 = dst.reshape(-1).view(torch.uint8)
                    base_ptr = int(src_u8.data_ptr())
                    wave_groups.append(
                        [
                            (
                                dst_u8[off:end],
                                src_u8[off:end],
                                base_ptr + off if is_mmap else 0,
                                end - off if is_mmap else 0,
                            )
                            for off in range(0, nbytes, _SHARE_CHUNK_BYTES)
                            for end in (min(off + _SHARE_CHUNK_BYTES, nbytes),)
                        ]
                    )
            commits.append((name, orig, rebind, storage, shape, dst))
        _exec(_interleave_chunks(wave_groups), pool)
        for name, orig, rebind, storage, shape, dst in commits:
            if rebind:
                with torch.inference_mode(caller_inf or orig.is_inference()), torch.no_grad():
                    orig.set_(storage, 0, shape)
            else:
                owners[name][name] = dst

    def _run_all(pool: ThreadPoolExecutor | None) -> None:
        for wave in waves:
            _run_wave(wave, pool)
        _exec(prefault_tasks, pool)

    if est_chunks <= 1:
        _run_all(None)
        return
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=_host_io_workers(est_chunks)) as pool:
            _run_all(pool)
    finally:
        torch.set_num_threads(prev_threads)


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


def _has_tensor_arrays(compiled: Any) -> bool:
    metadata = compiled._get_metadata() if hasattr(compiled, "_get_metadata") else None
    return isinstance(metadata, tuple) and any(
        getattr(info, "array_extent", None) is not None for info in metadata[0]
    )


def _matches_spec_shape(info: Any, shape: Sequence[int]) -> bool:
    """Compare a stacked upload's leading shard count and local element shape."""
    extent = getattr(info, "array_extent", None)
    if extent is not None:
        if not shape or shape[0] != extent:
            return False
        shape = shape[1:]
        if getattr(info, "layout", None) == "NZ":
            from pypto.ir.param_info import arg_shape_as_declared

            shape = arg_shape_as_declared(shape, info)
    return _matches_shape(tuple(info.shape), shape)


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
                extent = getattr(info, "array_extent", None)
                if extent is not None and spec.is_resident and spec.resident != "stacked":
                    mismatches.append(f"{name}: a tensor array cannot reside on a single worker")
                if extent is None and spec.resident == "stacked":
                    mismatches.append(f"{name}: stacked residency requires a pl.Array of tensors")
                canonical = _matches_spec_shape(info, expected_shape)
                packed = spec.upload_shape is not None and _matches_spec_shape(info, spec.upload_shape)
                if not (canonical or packed):
                    declared = artifact_shape if extent is None else (extent, *artifact_shape)
                    mismatches.append(f"{name}: shape spec={expected_shape} artifact={declared}")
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
) -> None:
    """Validate the spec ABI of a live compiled artifact and stamp directions.

    Signature-driven JIT compilation does not consume tensor sample arguments,
    so a successful compile alone cannot prove that the caller's specs still
    match the annotated program. Compare the normalized parameter name, kind,
    shape, and dtype before either compile-only success or replay, then copy
    each parameter's direction onto its spec.

    Lightweight test doubles without metadata are ignored; real L2 and L3
    compiled programs both expose ``_get_metadata``.
    """
    metadata_getter = getattr(compiled, "_get_metadata", None)
    if not callable(metadata_getter):
        return
    metadata = metadata_getter()
    if not isinstance(metadata, tuple) or len(metadata) != 3:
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


def bind_host_array(worker: Any, tensor: torch.Tensor) -> tuple[Any, ...]:
    """Bind shared CPU rows to an ordered HOST tensor array without copying.

    Keep the original tensor alive until the prepared worker completes the run.
    """
    from pypto.runtime.distributed_runner import bind_host_tensors

    if tensor.device.type != "cpu" or not tensor.is_shared() or tensor.ndim < 2:
        raise ValueError("A HOST tensor array requires a shared CPU tensor shaped [ranks, *element_shape]")
    return bind_host_tensors(worker._w, {"shards": list(tensor.unbind(0))})["shards"]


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
    by_name = {_strip_ssa_suffix(info.name): info for info in infos}
    active: list[TensorSpec] = []
    for spec in candidates:
        assert spec.upload_shape is not None and spec.pack_for_upload is not None
        if _matches_spec_shape(by_name[spec.name], spec.upload_shape):
            active.append(spec)
    if not active:
        return {}

    caller_inf = torch.is_inference_mode_enabled()
    caller_grad = torch.is_grad_enabled()

    def _pack_one(spec: TensorSpec) -> tuple[str, torch.Tensor]:
        assert spec.upload_shape is not None and spec.pack_for_upload is not None
        with torch.inference_mode(caller_inf), torch.set_grad_enabled(caller_grad):
            value = spec.pack_for_upload(tensors)
        if tuple(value.shape) != tuple(spec.upload_shape) or value.dtype != spec.dtype:
            raise ValueError(
                f"packed tensor {spec.name!r} must have shape {spec.upload_shape} and dtype {spec.dtype}"
            )
        return spec.name, value

    if len(active) == 1:
        name, value = _pack_one(active[0])
        return {name: value}

    workers = _host_io_workers(len(active))
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, prev_threads // workers))
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(_pack_one, active))
    finally:
        torch.set_num_threads(prev_threads)
    return dict(pairs)


def _prepare_accepts_inherited_host_tensors(compiled: Any) -> bool:
    """Return True when *compiled.prepare* supports ``inherited_host_tensors``."""
    prepare_fn = getattr(compiled, "prepare", None)
    if not callable(prepare_fn):
        return False
    try:
        params = inspect.signature(inspect.unwrap(prepare_fn)).parameters
    except (TypeError, ValueError):
        return False
    if "inherited_host_tensors" in params:
        return True
    has_varkw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
    return has_varkw and getattr(type(compiled), "__module__", "").startswith("pypto.")


def _inherited_upload_entries(
    upload: dict[str, torch.Tensor], readonly: set[str],
) -> tuple[Any, ...]:
    """Build ``inherited_host_tensors`` entries with verified cross-process ``MAP_SHARED`` backing."""
    ro_cls = _readonly_host_tensor_cls()
    vmas: list[tuple[int, int]] | None = None
    vmas_loaded = False
    entries: list[Any] = []
    for name in sorted(upload):
        t = upload[name]
        if t.device.type != "cpu" or not t.is_contiguous() or t.nbytes <= 0:
            continue
        if name in readonly:
            if ro_cls is not None:
                entries.append(ro_cls(t))
            continue
        if not t.is_shared():
            continue
        if not vmas_loaded:
            vmas = _proc_writable_shared_vmas()
            vmas_loaded = True
        if _vmas_cover_range(vmas, int(t.data_ptr()), int(t.nbytes)):
            entries.append(t)
    return tuple(entries)


def _upload_resident_specs(
    rt: Any,
    resident_specs: list[TensorSpec],
    pure_out_names: set[str],
    upload: dict[str, torch.Tensor],
    packed_names: set[str],
    resident_handles: list[tuple[str, Any, bool, int]],
) -> None:
    """Allocate and upload *resident_specs*, grouping single-card uploads into one ordered task per worker."""
    if not resident_specs:
        return
    for s in resident_specs:
        if s.resident == "stacked" and s.name not in pure_out_names and not hasattr(rt, "alloc_stacked_tensor"):
            raise ValueError(
                f"TensorSpec {s.name!r}: resident=\"stacked\" needs a pypto runtime "
                f"exposing DistributedWorker.alloc_stacked_tensor; this runtime lacks it."
            )

    def _alloc_single(s: TensorSpec) -> tuple[str, Any, bool, int]:
        wid = int(s.resident)
        shape = tuple(upload[s.name].shape if s.name in packed_names else s.shape)
        init = None if s.name in pure_out_names else upload[s.name]
        return (s.name, rt.alloc_tensor(shape, s.dtype, init=init, worker_id=wid), False, wid)

    def _flush_single_batch(batch: list[TensorSpec]) -> None:
        if not batch:
            return
        groups: dict[int, list[int]] = {}
        for idx, spec in enumerate(batch):
            groups.setdefault(int(spec.resident), []).append(idx)
        if len(groups) <= 1:
            resident_handles.extend(_alloc_single(s) for s in batch)
            return
        lock = threading.Lock()
        slots: list[tuple[str, Any, bool, int] | None] = [None] * len(batch)
        start_idx = len(resident_handles)

        def _run_group(indices: list[int]) -> None:
            for idx in indices:
                entry = _alloc_single(batch[idx])
                with lock:
                    slots[idx] = entry
                    resident_handles.append(entry)

        with ThreadPoolExecutor(max_workers=min(_MAX_RESIDENT_UPLOAD_WORKERS, len(groups))) as pool:
            list(pool.map(_run_group, groups.values()))
        with lock:
            resident_handles[start_idx:] = [e for e in slots if e is not None]

    single_batch: list[TensorSpec] = []
    for s in resident_specs:
        if s.resident == "stacked":
            _flush_single_batch(single_batch)
            single_batch.clear()
            handle = (
                _alloc_empty_stacked_tensor(rt, s)
                if s.name in pure_out_names
                else rt.alloc_stacked_tensor(upload[s.name])
            )
            resident_handles.append((s.name, handle, True, 0))
        else:
            single_batch.append(s)
    _flush_single_batch(single_batch)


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
    replay: _ReplayInputs | None = None,
    dispatch_slots: int = 1,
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

    Validation runs on the first dispatch and propagates its ``AssertionError``;
    a failure in the benchmark rounds that follow is logged, not raised. Returns
    a :class:`BenchmarkStats` or ``None``.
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
    if dispatch_slots not in (1, 2):
        raise ValueError("dispatch_slots must be 1 or 2")
    if dispatch_slots > 1 and not persistent:
        raise ValueError("dispatch_slots > 1 requires persistent=True")

    # Per-call IO + resident upload sources must be shared memory before prepare().
    pure_out_names = _l3_pure_out_names(compiled)
    run_config = cfg
    bench = _bench_enabled() if benchmark_enabled is None else benchmark_enabled
    tensor_specs = [spec for spec in specs if isinstance(spec, TensorSpec)]
    resident_specs = [spec for spec in tensor_specs if spec.is_resident]
    output_specs = [s for s in tensor_specs if s.direction == "out" and not s.is_resident]
    if dispatch_slots == 2:
        if not bench:
            raise ValueError("dispatch_slots=2 requires a benchmark (PYPTO_BENCH=1)")
        # Cloning recurrent state would lose updates from the preceding dispatch.
        writable = [s.name for s in resident_specs if s.direction != "in"]
        if writable:
            raise ValueError(
                "dispatch_slots=2 cannot share writable resident state without ordered runtime support: "
                + ", ".join(writable)
            )
        if any(s.direction not in ("in", "out") for s in tensor_specs):
            raise ValueError("dispatch_slots=2 requires read-only inputs and slot-local pure outputs")
    slot_outputs = (
        [
            {
                s.name: torch.empty_like(
                    tensors[s.name], device="cpu", memory_format=torch.contiguous_format,
                ).share_memory_()
                for s in output_specs
            }
            for _ in range(dispatch_slots)
        ]
        if bench and dispatch_slots > 1
        else []
    )
    pre_share_outputs = {n: tensors[n] for n in _output_spec_names(tensor_specs) if n in tensors}
    resident_out_names = _output_spec_names(resident_specs)
    overrides = _packed_resident_inputs(compiled, specs, tensors)
    packed_names = set(overrides)
    readonly = set()
    mapped = set()
    if replay is not None:
        readonly = replay.readonly.keys() - packed_names
        overrides.update((name, replay.readonly[name]) for name in readonly)
        mapped = replay.mapped - packed_names
    caller_outputs = {
        s.name for s in tensor_specs
        if replay is None and s.name in pre_share_outputs and s.init_value is not None
    }
    _share_in_place(
        tensors, overrides=overrides, readonly=readonly, mapped=mapped, preserve_storage=caller_outputs,
    )
    slot_upload = {
        f"__dispatch_slot_{slot}_{spec.name}": slot_outputs[slot][spec.name]
        for slot in range(len(slot_outputs))
        for spec in output_specs
    }
    upload = {**tensors, **overrides, **slot_upload}
    res_views = {n: o for n, o in pre_share_outputs.items() if n in resident_out_names and tensors.get(n) is not o}
    io_views = {n: o for n, o in pre_share_outputs.items() if n not in resident_out_names and tensors.get(n) is not o}
    del pre_share_outputs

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
        if bench or persistent:
            reset = False if bench else reset_persistent_windows
            prepare_kwargs.update(_persistent_window_options(compiled.prepare, reset))
        if window_sources is not None and not external_windows:
            prepare_kwargs["window_sources"] = window_sources
        if upload and _prepare_accepts_inherited_host_tensors(compiled):
            inherited = _inherited_upload_entries(upload, readonly)
            if any(slot_outputs):
                inherited_ptrs = {
                    entry.data_ptr() for entry in inherited if isinstance(entry, torch.Tensor)
                }
                if any(
                    output.data_ptr() not in inherited_ptrs
                    for slot in slot_outputs
                    for output in slot.values()
                ):
                    raise ValueError(
                        "two-slot dispatch output buffers must be registered before worker startup"
                    )
            if inherited:
                prepare_kwargs["inherited_host_tensors"] = inherited
        elif any(slot_outputs):
            raise ValueError(
                "dispatch_slots > 1 requires prepare() to support inherited_host_tensors"
            )
        with _rank_start(compiled, run_config):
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
                _upload_resident_specs(
                    rt, resident_specs, pure_out_names, upload, packed_names, resident_handles
                )
                # Resident weights replace their host buffer in the arg list;
                # everything else stays per-call IO / scalars.
                nz_names = {
                    _strip_ssa_suffix(info.name) for info in param_infos
                    if getattr(info, "layout", None) == "NZ" and len(info.shape or ()) == 5
                    and getattr(info, "array_extent", None) is None
                }
                resident_args = {
                    name: _stacked_nz_argument(rt, handle) if stacked and name in nz_names else handle
                    for name, handle, stacked, _ in resident_handles
                }
                # A model may keep the same array ABI for resident state and
                # per-step CPU inputs. Bind the latter once after worker init.
                host_arrays = {
                    _strip_ssa_suffix(info.name) for info in param_infos
                    if getattr(info, "array_extent", None) is not None
                } - resident_args.keys()
                resident_args.update(
                    (name, bind_host_array(rt, tensors[name])) for name in host_arrays
                )

                def _dispatch_args(
                    benchmark_dispatch_index: int | None,
                    frame_outputs: Mapping[str, torch.Tensor] | None = None,
                ) -> list[Any]:
                    arg_overrides = {**resident_args, **(frame_outputs or {})}
                    if frame_outputs:
                        for name in host_arrays.intersection(frame_outputs):
                            arg_overrides[name] = bind_host_array(rt, frame_outputs[name])
                    regular_args = _ordered_args(
                        specs, tensors, scalar_specs_eff,
                        ctypes_scalars=False,
                        benchmark_dispatch_index=benchmark_dispatch_index,
                        overrides=arg_overrides,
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

    def _readback_and_sync(rt: Any, resident_handles: list[tuple[str, Any, bool, int]]) -> None:
        _readback_resident_outputs(rt, resident_specs, resident_handles, tensors)
        _sync_caller_outputs(res_views, tensors)

    def _readback_and_validate(rt: Any, resident_handles: list[tuple[str, Any, bool, int]]) -> None:
        _readback_and_sync(rt, resident_handles)
        if golden_outputs is not None:
            _validate(
                tensor_specs, tensors, golden_outputs, rtol, atol, compare_fn, scalar_specs_eff,
            )

    # Non-benchmark: one validation dispatch, no capture.
    if not bench:
        def _plain_dispatch(rt: Any, ordered_args: Callable, resident_handles: list) -> None:
            rt(*ordered_args(None), config=run_config)
            _sync_caller_outputs(io_views, tensors)
            if golden_outputs is not None or readback_outputs:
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
        # output, then complete the remaining warmup and measured launches.
        dispatch_index = 0

        def _run_one() -> None:
            nonlocal dispatch_index
            rt(*ordered_args(dispatch_index), config=run_config)
            dispatch_index += 1

        _run_one()
        _sync_caller_outputs(io_views, tensors)
        if golden_outputs is not None:
            _readback_and_validate(rt, resident_handles)
        if dispatch_slots == 1:
            for _ in range(warmup - 1):
                _run_one()
            for _ in range(rounds):
                _run_one()
        else:
            pending = deque()
            latest_slot = 0
            try:
                for _ in range(warmup - 1 + rounds):
                    slot = dispatch_index % dispatch_slots
                    args = ordered_args(dispatch_index, slot_outputs[slot])
                    pending.append((rt.submit(compiled, *args, config=run_config), slot))
                    dispatch_index += 1
                    latest_slot = slot
                    if len(pending) == dispatch_slots:
                        handle, _ = pending[0]
                        handle.result()
                        pending.popleft()
                while pending:
                    handle, _ = pending[0]
                    handle.result()
                    pending.popleft()
            except BaseException:
                while pending:
                    try:
                        pending[0][0].result()
                    except BaseException:
                        pass
                    pending.popleft()
                raise
            for spec in output_specs:
                target = tensors[spec.name]
                caller_inf = torch.is_inference_mode_enabled()
                with torch.inference_mode(caller_inf or target.is_inference()), torch.no_grad():
                    target.copy_(slot_outputs[latest_slot][spec.name])
        _sync_caller_outputs(io_views, tensors)
        if readback_outputs:
            _readback_and_sync(rt, resident_handles)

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

    check_runs = _a5_host_graph(compiled, cfg)
    # A lost chip.run can leave evenly sized rounds with valid run IDs.
    # Check the whole capture before PyPTO filters out rootless dispatches.
    if check_runs and "[HOSTLOG_DROPS]" in log_text:
        from simpler_setup.tools.strace_timing import parse_drop_summaries

        for pid, counts in parse_drop_summaries(log_text.splitlines()).items():
            if counts["total"]:
                print(f"[RUN] benchmark skipped: pid {pid} dropped host log records", flush=True)
                return None

    stats = _parse_stats_from_strace(
        log_text, rounds=rounds + warmup if check_runs else rounds,
        warmup=0 if check_runs else warmup, distributed=True,
    )
    if not stats.host_wall_us:
        print(
            "[RUN] benchmark unavailable: no [STRACE] markers captured "
            "(runtime built without SIMPLER_PROFILING)",
            flush=True,
        )
        return None
    if check_runs:
        stats = _checked_l3_samples(stats, warmup)
        if stats is None:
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
            output_names = [s.name for s in tensor_specs if s.is_output]
            outputs = _map_parallel(
                lambda name: torch.load(data_dir / "out" / f"{name}.pt", weights_only=True), output_names
            )
            return dict(zip(output_names, outputs, strict=True))

        scratch: dict[str, Any] = {}
        for spec in specs:
            if isinstance(spec, ScalarSpec):
                scratch[spec.name] = scalar_specs_eff[spec.name].to_python()
            elif spec.is_input:
                scratch[spec.name] = tensors[spec.name].clone()
            else:
                # Tensor initializers and factories may return the dispatch's
                # buffer itself. Keep its reference output independent.
                scratch[spec.name] = spec.create_tensor().clone()
        golden_fn(scratch)
        golden_outputs = {spec.name: scratch[spec.name] for spec in tensor_specs if spec.is_output}
        if save_data:
            _save_tensors(work_dir / "data" / "out", golden_outputs)
        return golden_outputs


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
    runtime_dir: str | None,
    save_data: bool,
    a5_default_runtime: str | None,
    window_sources: Mapping[str, Sequence[BinaryIO | torch.Tensor]] | None = None,
    window_memory_source: str = "host",
    persistent: bool = False,
    reset_persistent_windows: bool | None = None,
    dispatch_slots: int = 1,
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

    data_dir = Path(golden_data) if golden_data is not None else None
    tensor_specs = [s for s in specs if isinstance(s, TensorSpec)]
    scalar_specs = [s for s in specs if isinstance(s, ScalarSpec)]

    start = time.time()
    work_dir: Path | None = None

    def _fail(error: str) -> RunResult:
        return RunResult(
            passed=False, error=error,
            execution_time=time.time() - start, work_dir=work_dir,
        )

    if dispatch_slots not in (1, 2):
        return _fail("dispatch_slots must be 1 or 2")
    if dispatch_slots == 2 and not compile_only:
        if not _bench_enabled() or not persistent:
            return _fail("dispatch_slots=2 requires PYPTO_BENCH=1 and persistent=True")
        if not any(s.is_resident for s in tensor_specs) and window_sources is None:
            return _fail("dispatch_slots=2 requires a prepared L3 worker with resident tensors or windows")

    compile_state: Any = None
    try:
        cfg = normalize_config(config)
        _validate_unique_spec_names(specs)
        _validate_stepped_swimlane(scalar_specs, cfg)
        if data_dir is not None and not data_dir.is_dir():
            raise ValueError(f"golden_data is not a directory: {data_dir}")
        if prologue is not None:
            compile_state = prologue(scalar_specs, data_dir)
    except ValueError as e:
        return _fail(str(e))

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

    device_dispatch = prepare_device_dispatch(compiled, cfg) if prepare_device_dispatch is not None else None

    # A data_dir saved by a program with no golden_fn holds in/ but no out/.
    # Replaying it reuses the inputs; there is simply nothing to validate.
    inputs_only_replay = (
        data_dir is not None
        and golden_fn is None
        and not (data_dir / "out").is_dir()
    )
    if inputs_only_replay:
        print("[RUN]   golden_data has no out/: reusing inputs only", flush=True)

    replay = _ReplayInputs() if data_dir is not None else None
    try:
        with _Stage("generate inputs"):
            tensors, scalar_specs_eff = _prepare_inputs(
                specs, tensor_specs, scalar_specs, data_dir, work_dir, save_data,
                require_outputs=not inputs_only_replay, replay=replay, return_tensors=return_tensors,
            )
    except ValueError as e:
        return _fail(str(e))

    golden_outputs: dict[str, torch.Tensor] | None = None
    if not inputs_only_replay and (golden_fn is not None or golden_data is not None):
        golden_outputs = _compute_golden(
            specs, tensor_specs, scalar_specs_eff, tensors,
            work_dir, data_dir, golden_fn, save_data,
        )

    benchmark_enabled = device_dispatch is None and _bench_enabled()
    if dispatch_slots == 2 and device_dispatch is not None:
        return _fail("dispatch_slots=2 is unavailable through one-shot device dispatch")
    if benchmark_enabled and _rank_start_supported(compiled, cfg) is False:
        if dispatch_slots == 2:
            return _fail("dispatch_slots=2 requires a uniform all-rank dispatch for the start gate")
        # The HCCL barrier would deadlock on partial rank schedules.
        # Keep correctness coverage without entering that timing path.
        print("[RUN] benchmark skipped: no uniform all-rank dispatch for the start gate", flush=True)
        benchmark_enabled = False
    stepped = sorted(n for n, s in scalar_specs_eff.items() if s.has_benchmark_step)
    if benchmark_enabled and runtime_dir is not None and stepped:
        if dispatch_slots == 2:
            return _fail("dispatch_slots=2 cannot replay stepped scalars from runtime_dir")
        print(
            "[RUN]   benchmark skipped: runtime_dir replay cannot prove stepped "
            f"scalar(s) {stepped} reach the kernel; recompile to benchmark",
            flush=True,
        )
        benchmark_enabled = False

    def _pass(bench: Any) -> RunResult:
        total = time.time() - start
        if inputs_only_replay:
            skip_note = ", validation skipped: golden_data has no out/"
        elif golden_outputs is None:
            skip_note = ", validation skipped: no golden_fn or golden_data"
        else:
            skip_note = ""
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
    if device_dispatch is None and (
        any(s.is_resident for s in tensor_specs) or window_sources is not None or _has_tensor_arrays(compiled)
    ):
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
                    dispatch_slots=dispatch_slots,
                    readback_outputs=return_tensors,
                    replay=replay,
                )
            except (AssertionError, ValueError) as e:
                return _fail(str(e))
        if dispatch_slots == 2 and bench is None:
            return _fail("dispatch_slots=2 benchmark produced no timing samples")
        return _pass(bench)

    with _Stage("runtime"):
        if device_dispatch is not None:
            device_dispatch(
                compiled, specs, tensors, scalar_specs_eff, cfg,
                readback_outputs=golden_outputs is not None or return_tensors, window_sources=window_sources,
                window_memory_source=window_memory_source,
                persistent=persistent, reset_persistent_windows=reset_persistent_windows,
            )
        else:
            _dispatch(compiled, specs, tensors, scalar_specs_eff, cfg)

    # Validate the dedicated correctness dispatch before benchmark launches
    # mutate output or inout tensors in place.
    if golden_outputs is not None:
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


def _requires_signature_compile(fn: Any) -> bool:
    """Identify parameters whose binding cannot be represented by a single tensor sample."""
    func = getattr(fn, "_func", fn)
    if not callable(func):
        return False
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    try:
        import pypto.language as pl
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
        if isinstance(inner, pl.Array) and isinstance(inner.dtype, pl.Tensor):
            return True
    return False


def _jit_entry(
    fn: Any,
    specs: list[TensorSpec | ScalarSpec],
    constexpr: Mapping[str, Any] | None = None,
) -> tuple[
    Callable[[Any, Any], Any],
    Callable[[list[ScalarSpec], Path | None], Any],
    str,
]:
    """``(compile_step, prologue, label)`` for a ``@pl.jit`` callable.

    The prologue resolves scalar inputs. Only the compile step consumes
    the separate constexpr bindings.
    """
    constants = constexpr or {}

    def _prologue(
        scalar_specs: list[ScalarSpec], data_dir: Path | None
    ) -> dict[str, ScalarSpec]:
        if constants:
            # Signature compilation can silently ignore an unknown keyword.
            names = getattr(fn, "param_names", None)
            spec_names = {spec.name for spec in specs}
            for name in constants:
                if name == "config" or name in spec_names:
                    raise ValueError(f"constexpr argument {name!r} conflicts with config or specs")
                if names is not None and name not in names:
                    raise ValueError(f"unknown constexpr argument {name!r}")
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
        if any(spec.compile_runtime for spec in scalar_specs) or _requires_signature_compile(fn):
            import pypto.language as pl

            # Runtime scalars, external windows and tensor arrays use
            # annotation-driven signature compilation: omit every tensor sample
            # and provide all scalar parameters by name.
            scalar_compile_args = {
                spec.name: (
                    pl.RUNTIME
                    if spec.compile_runtime
                    else compile_scalars[spec.name].to_python()
                )
                for spec in scalar_specs
            }
            return fn.compile(config=cfg, **scalar_compile_args, **constants)
        # Sample tensors supply the shapes and dtypes for argument binding.
        dummy_args = [
            compile_scalars[spec.name].to_python()
            if isinstance(spec, ScalarSpec)
            else torch.empty(spec.upload_shape if spec.upload_shape is not None else spec.shape, dtype=spec.dtype)
            for spec in specs
        ]
        if constants:
            # A constexpr can appear between runtime parameters in the signature.
            samples = {spec.name: arg for spec, arg in zip(specs, dummy_args, strict=True)}
            return fn.compile(config=cfg, **samples, **constants)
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
    constexpr: Mapping[str, Any] | None = None,
    *,
    dispatch_slots: int = 1,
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
            runtime parameter order. A mismatched order is rejected, never reordered.
        constexpr: Named ``pl.constexpr`` arguments for fresh JIT compilation.
            Omit these parameters from *specs*. Replay uses the values already
            compiled into *runtime_dir*.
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
            (``prepare(persistent=True)``). Current PyPTO retains window contents.
            Kernels must manage signal counters and data validity across calls.
        dispatch_slots: One (default) waits for each call to finish. Selecting
            two allows overlapping resident benchmark calls and declares that
            the caller isolates or orders conflicting local and remote accesses
            across calls, including communication windows. Sharing a domain
            adds no ordering. Use one slot if that guarantee cannot be made.
        reset_persistent_windows: ``None`` uses the runtime default. ``False``
            requests retained contents on older runtimes. ``True`` requires a
            runtime that supports clearing windows between dispatches.
        return_tensors: Include the host input/output buffers in
            :attr:`RunResult.tensors` so callers can run their own post-checks
            (e.g. finite-output smoke checks) without a golden.

    Returns:
        :class:`RunResult`.
    """
    if constexpr is not None and not isinstance(constexpr, Mapping):
        return RunResult(passed=False, error="constexpr must map parameter names to compile-time values")
    # A JITFunction exposes compile(); a @pl.program class evaluates to an
    # ir.Program, which does not.
    if callable(getattr(fn, "compile", None)):
        compile_step, prologue, compile_label = _jit_entry(fn, specs, constexpr)
    elif constexpr:
        return RunResult(passed=False, error="constexpr arguments require a JIT function")
    else:
        compile_step, prologue, compile_label = _program_entry(fn, specs)
    preparation = nullcontext()
    if count := os.environ.get("PYPTO_CI_DEVICE_COUNT"):
        from ci_device import prepare_dispatch

        preparation = prepare_dispatch(int(count))
    with _log_level_scope(config), preparation as prepare_device_dispatch:
        return _run_pipeline(
            specs,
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
            runtime_dir=runtime_dir,
            save_data=save_data,
            a5_default_runtime=a5_default_runtime,
            window_sources=window_sources,
            window_memory_source=window_memory_source,
            persistent=persistent,
            reset_persistent_windows=reset_persistent_windows,
            dispatch_slots=dispatch_slots,
            return_tensors=return_tensors,
            prepare_device_dispatch=prepare_device_dispatch,
        )


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="Golden harness off-device utilities.")
    parser.add_argument(
        "--prewarm-golden-data",
        type=Path,
        required=True,
        help="Populate OS page cache on CPU for any cold .pt files before device submission.",
    )
    args = parser.parse_args(argv)
    prewarm_golden_data(args.prewarm_golden_data)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
