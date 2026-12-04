# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build and load the resident A5 hard-MIX image and typed host extension."""

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeVar

from pypto._identity import ToolchainIdentity, _file_digest, digest_record
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.runtime import pto_isa_include_dir

from .resident_pypto_leaf_emitter import DirectResidentLeafSpec, _emit_leaf, emit_direct_resident_leaf

if TYPE_CHECKING:
    from pypto.jit.artifact_cache import ArtifactHandle

__all__ = [
    "DirectResidentArtifact",
    "DirectResidentLeafSpec",
    "DirectResidentManifest",
    "build_direct_resident",
    "emit_direct_resident_leaf",
]

# Keep this ordered list identical to the native hard-MIX control.
_A5_FLAGS = (
    "-xcce",
    "-fPIC",
    "-Xhost-start",
    "-Xhost-end",
    "-mllvm",
    "-cce-aicore-stack-size=0x8000",
    "-mllvm",
    "-cce-aicore-function-stack-size=0x8000",
    "-mllvm",
    "-cce-aicore-record-overflow=false",
    "-mllvm",
    "-cce-aicore-addr-transform",
    "-mllvm",
    "-cce-aicore-dcci-insert-for-scalar=false",
    "--cce-aicore-arch=dav-c310",
    "-DREGISTER_BASE",
    "-std=c++17",
    "-O3",
    "-fno-jump-tables",
    "-mllvm",
    "-cce-vf-aa-between-iters=true",
)
_ARCH_FLAG = "--cce-aicore-arch=dav-c310"
_HOST_FLAGS = ("-fPIC", "-O3", "-std=c++17", "-pthread")
_BINDING_FLAGS = ("-fvisibility=hidden", "-DNB_COMPACT_ASSERTIONS")
_METADATA = "direct_resident.json"
T = TypeVar("T")
_EXTENSION_LOCK = threading.Lock()


@dataclass(frozen=True)
class DirectResidentManifest:
    """Inputs for one native A5 image and one nanobind extension.

    Include directories retain their search order after the SDK headers.
    List original launch and host-stub names in `symbols` to namespace each
    product. The host binding uses `PYPTO_DIRECT_MODULE` for NB_MODULE and
    exports `PYPTO_DIRECT_ABI` as its `abi_digest`. An optional ABI probe
    compiles with device flags, but never enters the linked image.
    """

    device_sources: tuple[Path, ...]
    host_sources: tuple[Path, ...]
    include_dirs: tuple[Path, ...]
    generated_headers: tuple[Path, ...]
    abi_schema: Mapping[str, object]
    symbol_prefix: str
    symbols: tuple[str, ...] = ()
    extra_flags: tuple[str, ...] = ()
    timing_mode: str = "production"
    output_dir: Path | None = None
    build_jobs: int = 16
    version: int = 1
    host_flags: tuple[str, ...] = ()
    device_abi_probe: Path | None = None
    leaves: tuple[DirectResidentLeafSpec, ...] = ()

    def __post_init__(self) -> None:
        if self.version != 1:
            raise ValueError(f"Unsupported direct-resident manifest version {self.version}")
        if not self.device_sources or not self.host_sources or self.build_jobs < 1:
            raise ValueError("Direct-resident builds require device/host sources and positive build_jobs")
        names = (self.symbol_prefix, *self.symbols)
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in names):
            raise ValueError(f"Invalid C identifiers for direct-resident symbols: {names}")
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("Duplicate direct-resident symbol names")
        headers = tuple(leaf.header_name for leaf in self.leaves)
        if len(headers) != len(set(headers)):
            raise ValueError("Duplicate direct-resident leaf headers")
        _abi_record(self.abi_schema)


def _abi_record(schema: Mapping[str, object]) -> dict[str, Any]:
    # Snapshot the public JSON schema so caller mutations cannot change a running build.
    record = json.loads(json.dumps(dict(schema), sort_keys=True, allow_nan=False))
    exports = record.get("exports", [])
    if not isinstance(exports, list) or any(
        not isinstance(item, str) or not item.isidentifier() for item in exports
    ):
        raise ValueError("Direct-resident ABI exports must be a list of Python identifiers")
    return record


@dataclass(frozen=True)
class DirectResidentArtifact:
    """Validated paired artifacts. Metadata access is CPU-only."""

    _handle: "ArtifactHandle"
    cache_hit: bool

    @property
    def digest(self) -> str:
        """Content identity of this pair."""
        return self._handle.key.digest

    @property
    def directory(self) -> Path:
        """Immutable directory containing the complete host and device pair."""
        return self._handle.directory

    @property
    def metadata(self) -> dict[str, Any]:
        """Read the ABI, toolchain and exported symbol metadata without loading code."""
        return json.loads((self.directory / _METADATA).read_text())

    @property
    def host_path(self) -> Path:
        """Path of the nanobind host extension."""
        return self.directory / self.metadata["host"]

    @property
    def device_path(self) -> Path:
        """Path of the linked mixed A5 image."""
        return self.directory / self.metadata["device"]

    def load_host(
        self, abi_schema: Mapping[str, object], *, mock_loader: Callable[[Path, str], T] | None = None
    ) -> ModuleType | T:
        """Validate the pair and load its host API, or verify a mock without dlopen."""
        from pypto.jit.artifact_cache import ArtifactStore  # noqa: PLC0415

        lookup = ArtifactStore(self._handle.cache_root).lookup(self._handle.key, self._handle.spec)
        if lookup.handle is None:
            raise RuntimeError(f"Direct-resident artifact failed pair validation: {lookup.reason}")
        metadata = self.metadata
        abi = _abi_record(abi_schema)
        if digest_record(abi) != metadata["abi_digest"]:
            raise ValueError("Requested direct-resident ABI does not match the artifact")
        host = self.directory / metadata["host"]
        if mock_loader is not None:
            module = mock_loader(host, metadata["module"])
        else:
            module = _load_extension(host, metadata["module"])
        if getattr(module, "abi_digest", None) != metadata["abi_digest"]:
            raise ValueError("Direct-resident host extension returned a mismatched ABI digest")
        for export in abi.get("exports", []):
            if not callable(getattr(module, export, None)):
                raise ValueError(f"Direct-resident host extension is missing ABI export {export!r}")
        return module


def _load_extension(path: Path, name: str) -> ModuleType:
    # Serialize concurrent rank setup and keep the native module alive for
    # the entire lifetime of any prepared controller it made.
    with _EXTENSION_LOCK:
        module = sys.modules.get(name)
        if module is None:
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load direct-resident host extension at {path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
        return module


@dataclass(frozen=True)
class _BuildTools:
    ccec: str
    host_cxx: str
    cann_root: Path
    runtime_root: Path
    isa_include: Path
    nanobind_root: Path
    device_linker: str


def _resolve_tools() -> _BuildTools:
    # SDK resolution is build-only and needs neither a Worker nor the binding
    # of any device resources.
    from simpler import env_manager  # noqa: PLC0415
    from simpler_setup.environment import PROJECT_ROOT  # noqa: PLC0415
    from simpler_setup.toolchain import CCECToolchain, GxxToolchain  # noqa: PLC0415

    from pypto.runtime import check_runtime_pin  # noqa: PLC0415

    check_runtime_pin()
    cann_root = Path(env_manager.ensure("ASCEND_HOME_PATH"))
    ccec = CCECToolchain("a5")
    host_cxx = shutil.which(GxxToolchain().cxx_path)
    if not host_cxx:
        raise FileNotFoundError("The SDK host C++ compiler is not on PATH")
    override = os.environ.get("PYPTO_DIRECT_NANOBIND_ROOT")
    if override:
        nanobind = Path(override)
    else:
        spec = importlib.util.find_spec("nanobind")
        if spec is None or not spec.origin:
            raise ImportError("Direct-resident builds require nanobind or PYPTO_DIRECT_NANOBIND_ROOT")
        nanobind = Path(spec.origin).parent
    return _BuildTools(
        ccec.cxx_path,
        host_cxx,
        cann_root,
        PROJECT_ROOT,
        pto_isa_include_dir(),
        nanobind.resolve(),
        ccec.linker_path,
    )


def _run(command: list[str], directory: Path) -> str:
    env = dict(os.environ, TMPDIR=str(directory), TMP=str(directory), TEMP=str(directory))
    result = subprocess.run(
        command,
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=float(os.environ.get("PYPTO_COMPILER_TIMEOUT", "900")),
    )
    if result.returncode:
        raise RuntimeError(
            f"Direct-resident compiler failed ({result.returncode}): {shlex.join(command)}\n{result.stderr}"
        )
    return result.stdout + result.stderr


def _paths(paths: tuple[Path, ...]) -> list[str]:
    return [str(path.absolute()) for path in paths]


def _inputs(paths: set[Path]) -> dict[str, tuple[int, str]]:
    return {str(path): _file_digest(path) for path in sorted(paths)}


def _dependencies(command: list[str], source: str, directory: Path) -> set[Path]:
    # -M with a unique fixed target gives a Make rule including system
    # headers. CCEC dependency queries use one pass per physical core.
    data = _run([*command, "-M", "-MT", "resident", source], directory)
    _, marker, rule = data.partition("resident:")
    if not marker:
        raise RuntimeError(f"Direct-resident dependency scan produced no Make rule for {source}")
    rule = rule.replace("\\\n", "").splitlines()[0]
    paths = set()
    for word in re.findall(r"(?:\\.|[^\s\\])+", rule):
        path = Path(re.sub(r"\\(.)", r"\1", word).replace("$$", "$"))
        paths.add(path if path.is_absolute() else directory / path)
    return paths | {Path(source)}


def _tool_identity(command: str, directory: Path) -> tuple[str, tuple[int, str], str]:
    return command, _file_digest(Path(command)), _run([command, "--version"], directory).strip()


def build_direct_resident(manifest: DirectResidentManifest) -> DirectResidentArtifact:
    """Build or reuse a validated native artifact without initializing an NPU."""
    root = os.environ.get("PYPTO_PROG_BUILD_DIR")
    output_dir = manifest.output_dir or root
    if not output_dir:
        raise ValueError("Set PYPTO_PROG_BUILD_DIR or a direct-resident output_dir")
    base = Path(output_dir).resolve()
    if root and not base.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Direct-resident output_dir must be inside PYPTO_PROG_BUILD_DIR: {base}")
    base.mkdir(parents=True, exist_ok=True)
    abi = _abi_record(manifest.abi_schema)
    abi_digest = digest_record(abi)
    tools = _resolve_tools()
    with tempfile.TemporaryDirectory(prefix="direct-plan-", dir=base) as directory:
        return _build(manifest, tools, abi, abi_digest, base, Path(directory))


def _prepare_leaves(
    leaves: tuple[DirectResidentLeafSpec, ...], planning: Path
) -> tuple[dict[str, dict[str, object]], tuple[object, ...]]:
    if not leaves:
        return {}, ("native-ccec",)
    ptoas = find_ptoas_binary()
    if ptoas is None:
        raise FileNotFoundError("Direct-resident leaves require the selected PTOAS binary")
    ptoas = str(Path(ptoas).absolute())
    headers = planning / "leaves"
    headers.mkdir()
    records = {}
    for leaf in leaves:
        header, record = _emit_leaf(leaf, planning, ptoas)
        (headers / leaf.header_name).write_text(header)
        records[leaf.header_name] = record
    return records, _tool_identity(ptoas, planning)


def _build(
    manifest: DirectResidentManifest,
    tools: _BuildTools,
    abi: dict[str, Any],
    abi_digest: str,
    base: Path,
    planning: Path,
) -> DirectResidentArtifact:
    from pypto.jit._artifact_manifest import (  # noqa: PLC0415
        ArtifactKey,
        ArtifactSpec,
        ArtifactState,
        BuildKind,
    )
    from pypto.jit.artifact_cache import ArtifactStore, BuildDisposition  # noqa: PLC0415

    leaves, ptoas_identity = _prepare_leaves(manifest.leaves, planning)
    leaf_dir = planning / "leaves"
    leaf_flags = (f"-I{leaf_dir}",) if leaves else ()
    leaf_paths = {leaf_dir / name for name in leaves}
    cann, rt, nb = tools.cann_root, tools.runtime_root / "src", tools.nanobind_root
    includes = [
        f"-I{path}"
        for path in (
            tools.isa_include,
            cann / "include",
            cann / "pkg_inc",
            cann / "pkg_inc/runtime",
            cann / "pkg_inc/runtime/runtime",
            rt / "common",
            rt / "a5/runtime/percounter/runtime",
            rt / "common/task_interface",
            *_paths(manifest.include_dirs),
        )
    ]
    binding_includes = [
        f"-I{path}"
        for path in (
            sysconfig.get_path("include"),
            sysconfig.get_path("platinclude"),
            nb / "include",
            nb / "ext/robin_map/include",
        )
    ]
    host_flags = (*_HOST_FLAGS, *_BINDING_FLAGS, *manifest.host_flags, *includes, *binding_includes)
    device_flags = (*_A5_FLAGS, *includes)
    ds = _paths(manifest.device_sources)
    hs = [*_paths(manifest.host_sources), str(nb / "src/nb_combined.cpp")]
    checked = _paths((manifest.device_abi_probe,)) if manifest.device_abi_probe else []
    compiler_identity = _tool_identity(tools.ccec, planning)
    linker_identity = _tool_identity(tools.device_linker, planning)
    host_identity = _tool_identity(tools.host_cxx, planning)
    libraries = tuple(cann / "lib64" / f"lib{lib}.so" for lib in ("ascendcl", "runtime"))
    environment = ToolchainIdentity(
        pypto=digest_record(_inputs({Path(__file__)})),
        runtime=digest_record((str(rt), sys.implementation.cache_tag, host_identity)),
        pto_isa=digest_record(str(tools.isa_include)),
        ptoas=digest_record(ptoas_identity[0] if not leaves else ptoas_identity),
        device_toolchain=digest_record((compiler_identity, linker_identity, _inputs(set(libraries)))),
    )

    def symbol_names(tag: str) -> dict[str, str]:
        return {symbol: f"{manifest.symbol_prefix}_{tag}_{symbol}" for symbol in manifest.symbols}

    def definitions(tag: str) -> list[str]:
        return [f"-D{original}={name}" for original, name in symbol_names(tag).items()]

    def host_definitions(module: str) -> list[str]:
        return [
            f"-DPYPTO_DIRECT_MODULE={module}",
            f"-DNB_DOMAIN={module}",
            f'-DPYPTO_DIRECT_ABI="{abi_digest}"',
        ]

    # The supplied macro values name functions and the extension init symbol.
    # They are token renames and must not select a different include graph.
    def snapshot(tag: str, module: str) -> dict[str, tuple[int, str]]:
        # A mixed CCEC -M scan takes the host phase. Select both device
        # phases explicitly so AIV-only generated and local headers are checked.
        commands = [
            (
                [
                    tools.ccec,
                    *leaf_flags,
                    *(flag + suffix if flag == _ARCH_FLAG else flag for flag in device_flags),
                    *(("--cce-aicore-only",) if suffix else ()),
                    *definitions(tag),
                    *manifest.extra_flags,
                ],
                source,
            )
            for suffix in ("", "-cube", "-vec")
            for source in (*ds, *checked)
        ]
        commands.extend(
            ([tools.host_cxx, *host_flags, *definitions(tag), *host_definitions(module)], source)
            for source in hs
        )
        with ThreadPoolExecutor(max_workers=manifest.build_jobs) as pool:
            futures = [pool.submit(_dependencies, command, source, planning) for command, source in commands]
            deps = set().union(*(future.result() for future in futures))
        deps.update(Path(path) for path in _paths(manifest.generated_headers))
        absent = leaf_paths - deps
        if absent:
            raise ValueError(
                f"Device build did not include generated leaves: {sorted(p.name for p in absent)}"
            )
        return _inputs(deps - leaf_paths)

    before = snapshot("scan", "_pypto_resident_scan")
    specialization = digest_record(
        {
            "version": manifest.version,
            "abi": abi,
            "prefix": manifest.symbol_prefix,
            "symbols": manifest.symbols,
            "timing": manifest.timing_mode,
            "device_flags": (*device_flags, *manifest.extra_flags),
            "host_flags": host_flags,
            "device_sources": ds,
            "host_sources": hs,
            "abi_probe": checked,
            "generated_headers": _paths(manifest.generated_headers),
            **({"leaves": leaves} if leaves else {}),
        }
    )
    key = ArtifactKey(environment, digest_record(before), specialization)
    tag = key.digest[:24]
    module = f"_pypto_resident_{tag}"
    host_name = f"{module}{sysconfig.get_config_var('EXT_SUFFIX')}"
    device_name = f"lib{manifest.symbol_prefix}_{tag}_device.so"
    spec = ArtifactSpec(
        ArtifactState.BINARY_READY,
        # A single-chip pair with its own cache namespace and payload spec.
        BuildKind.SINGLE_CHIP,
        (_METADATA, host_name, device_name, *(f"leaves/{name}" for name in leaves)),
    )
    store = ArtifactStore(base / "direct-resident", private_root=base / "direct-resident-work")

    def compile_pair(directory: Path) -> None:
        try:
            with tempfile.TemporaryDirectory(prefix="objects-", dir=directory) as object_dir:
                work = Path(object_dir)
                device_objects = [work / f"device-{idx}.o" for idx in range(len(ds))]
                host_objects = [work / f"host-{idx}.o" for idx in range(len(hs))]
                d_cmd = [tools.ccec, *leaf_flags, *device_flags, *definitions(tag), *manifest.extra_flags]
                h_cmd = [tools.host_cxx, *host_flags, *definitions(tag), *host_definitions(module)]
                with ThreadPoolExecutor(max_workers=manifest.build_jobs) as pool:
                    commands = [
                        [*d_cmd, "-c", source, "-o", str(obj)]
                        for source, obj in zip(ds, device_objects, strict=True)
                    ]
                    commands.extend([*d_cmd, "-fsyntax-only", source] for source in checked)
                    commands.extend(
                        [*h_cmd, "-c", source, "-o", str(obj)]
                        for source, obj in zip(hs, host_objects, strict=True)
                    )
                    for result in [pool.submit(_run, command, work) for command in commands]:
                        result.result()
                lib_dir = f"-L{cann / 'lib64'}"
                _run(
                    [
                        tools.ccec,
                        "--cce-fatobj-link",
                        "-shared",
                        *map(str, device_objects),
                        lib_dir,
                        "-lruntime",
                        "-lascendcl",
                        "-o",
                        str(directory / device_name),
                    ],
                    work,
                )
                _run(
                    [
                        tools.host_cxx,
                        "-shared",
                        "-pthread",
                        *map(str, host_objects),
                        f"-L{directory}",
                        f"-l:{device_name}",
                        lib_dir,
                        "-lascendcl",
                        "-lruntime",
                        "-Wl,-rpath,$ORIGIN",
                        "-o",
                        str(directory / host_name),
                    ],
                    work,
                )
            for name in (host_name, device_name):
                output = directory / name
                if not output.is_file() or output.stat().st_size == 0:
                    raise RuntimeError(f"Direct-resident link produced no binary at {output}")
            if snapshot(tag, module) != before:
                raise RuntimeError("Direct-resident dependencies changed during compilation")
            if leaves:
                shutil.copytree(leaf_dir, directory / "leaves")
            (directory / _METADATA).write_text(
                json.dumps(
                    {
                        "version": manifest.version,
                        "artifact_kind": "direct_resident",
                        "host": host_name,
                        "device": device_name,
                        "module": module,
                        "timing_mode": manifest.timing_mode,
                        "abi_schema": abi,
                        "abi_digest": abi_digest,
                        "symbols": symbol_names(tag),
                        "tools": (compiler_identity, linker_identity, host_identity),
                        "dependencies": before,
                        **({"leaves": leaves, "ptoas": ptoas_identity} if leaves else {}),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
        except BaseException:
            shutil.rmtree(directory)
            raise

    result = store.get_or_build(key, spec, compile_pair)
    if result.private_directory is not None:
        shutil.rmtree(result.private_directory, ignore_errors=True)
    if result.handle is None:
        raise RuntimeError(f"Could not publish direct-resident artifact {key.digest}: {result.reason}")
    return DirectResidentArtifact(result.handle, result.disposition is BuildDisposition.HIT)
