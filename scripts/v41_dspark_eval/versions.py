# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select exact Git sources without switching an operator's working tree."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import warnings

from scripts.v41_dspark_eval.data_io import LOG, bootstrap_python_paths, default_serving_dir, default_workdir, question_snapshot_dir

# The model is pinned separately from the driver, which lives on an experimental PR.
DEFAULT_PINS = {
    "pypto_lib": "4c1cebccacf7f08a7afcdc7ae221a0492370439a",
    "pypto": "6cf29c34128ea5af279380c4303e745a6012d746",
    "simpler": "376e79aea27eeddfdc229483d07ec1e67e56cc7a",
    "pypto_serving": "e4173a7bc00de475894555ca1ca7e08a06e91ce3",
    "pto_isa": "b226bae3f4908b808f460882563df14c4d11b01f",
    "ptoas": "0.80",
}
# Manifests predating source pins were built with the original model and runtime.
_LEGACY_PINS = {
    **DEFAULT_PINS,
    "pypto": "0fe61b9c6c0487761a68ef2076e8a5ed836c5b64",
    "pypto_lib": "16d15428bfe76ca621795834e00f78704e2ac76c",
    "simpler": "6fd84a3e4271acacba80d0241442b5c7e89fffd4",
}
# Only the old compiler strips ELF alignment. Both compilers need the
# worker startup adapter when paired with the independently pinned runtime.
_PREVIOUS_PAIR = (_LEGACY_PINS["pypto"], DEFAULT_PINS["simpler"])
# PR2198's fixed evaluation lock uses this independently built PyPTO/Simpler
# pair. It needs the same A5 startup and text-only prebuild compatibility.
_PR2198_PAIR = (
    "6b5ef660c777678464fec3d5745aa0207670a0c9",
    "a64853f2c01629c3aae88dd6ca63a3b722c755fd",
)
# The local transfer environment uses the earlier PyPTO/Simpler pair that was
# already validated on the A5 host.  Its V4.1 entry still has the packed
# single-window Engram ABI and needs the same CANN 9.3 text-only bridge.
_FEEEF_PAIR = (
    "cf614d7d90f72b903c20c2297c99638193eecc03",
    "86bb641bc234eb1970215b44a5039dc9817be2f3",
)
WORKER_CAPACITY_PAIRS = {
    (DEFAULT_PINS["pypto"], DEFAULT_PINS["simpler"]),
    _PREVIOUS_PAIR,
}
# Text-only A5 kernels need the linker/assertion compatibility for PR2198 even
# though its older PyPTO does not use the worker-startup adapter.
TEXT_ONLY_PAIRS = WORKER_CAPACITY_PAIRS | {_PR2198_PAIR, _FEEEF_PAIR}
LEGACY_ALIGNMENT_PAIRS = {
    _PREVIOUS_PAIR,
    (_LEGACY_PINS["pypto"], _LEGACY_PINS["simpler"]),
}
REPOS = {
    "pypto_lib": "pypto-lib", "pypto": "pypto", "simpler": "simpler",
    "pypto_serving": "pypto-serving", "pto_isa": "pto-isa",
}
SOURCE_ROOT = Path(__file__).resolve().parents[2]
_MODEL_PATHS = ("models/deepseek_v4_1_flash", "golden")
_PINS_ENV = "V41_EVAL_PINS"
_RESOLVED_ENV = "V41_EVAL_RESOLVED"
DEFAULT_MODE = "latest"
_TRACKED = ("pypto_lib", "pypto", "simpler")
_MODE_ENV = "V41_EVAL_VERSION_MODE"
_LOWLAT_MODEL = "models/deepseek_v4_1_flash_lowlat"
_LOWLAT_TREES = {
    _LOWLAT_MODEL: "1d3e4e64c9fd1b694dae22ce8cd7f19a338ca251",
    "golden": "a6d6d03d4ece20426e4d50c36f48de2548e4d1d3",
}


def add_mode_arg(parser):
    parser.add_argument("--version-mode", choices=("latest", "fixed"),
                        help="latest (default) tracks three main branches at sync. fixed uses the frozen suite pins.")


def version_mode(args, config: dict) -> str:
    overrides = any(hasattr(args, key + "_commit") for key in REPOS) or hasattr(args, "ptoas_version")
    # Preserve explicit pins in legacy config files and command lines.
    default = "fixed" if "pins" in config or overrides else DEFAULT_MODE
    mode = getattr(args, "version_mode", None) or os.getenv(_MODE_ENV) or config.get("version_mode", default)
    if mode not in ("latest", "fixed"):
        raise ValueError(f"Invalid version_mode: {mode}")
    if mode == "latest" and overrides:
        raise ValueError("Use --version-mode fixed with explicit commit or PTOAS overrides")
    return mode


def sources_dir(workdir: Path) -> Path:
    return Path(os.environ.get("V41_EVAL_SOURCES") or workdir / "sources").expanduser().resolve()


def _main_head(key: str) -> str:
    url = f"https://github.com/hw-native-sys/{REPOS[key]}.git"
    ref = "refs/heads/main"
    output = subprocess.check_output(["git", "ls-remote", "--exit-code", url, ref], text=True, timeout=90)
    fields = output.split()
    if len(fields) != 2 or fields[1] != ref or not re.fullmatch("[0-9a-f]{40}", fields[0]):
        raise ValueError(f"Invalid main revision from {url}")
    return fields[0]


def _tracking_pins(sources: Path, sync: bool) -> dict:
    if sync:
        with ThreadPoolExecutor(max_workers=len(_TRACKED)) as pool:
            return dict(zip(_TRACKED, pool.map(_main_head, _TRACKED)))
    lock = sources / "latest.json"
    if not lock.is_file():
        raise ValueError(f"Missing {lock}. Run sync --version-mode latest before preparing or measuring.")
    pins = json.loads(lock.read_text(encoding="utf-8"))
    if (not isinstance(pins, dict) or pins.keys() != DEFAULT_PINS.keys()
            or pins["pypto_serving"] != DEFAULT_PINS["pypto_serving"]):
        raise ValueError(f"Invalid {lock}. Rerun sync.")
    return pins


def _tool_pins(pypto: Path, simpler: Path) -> dict:
    versions = (pypto / "toolchain/versions.env").read_text(encoding="utf-8")
    ptoas = re.findall(r"^PTOAS_VERSION=v?(\d+(?:\.\d+)+)$", versions, re.M)
    isa = (simpler / "pto_isa.pin").read_text(encoding="ascii").strip()
    if len(ptoas) != 1 or not re.fullmatch("[0-9a-f]{40}", isa):
        raise ValueError("Invalid PyPTO toolchain/versions.env or Simpler pto_isa.pin")
    return {"ptoas": ptoas[0], "pto_isa": isa}


def _save_lock(sources: Path, pins: dict) -> None:
    sources.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=sources, delete=False) as out:
        json.dump(pins, out, indent=2, sort_keys=True)
        out.write("\n")
    Path(out.name).replace(sources / "latest.json")


def add_version_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group(LOG.text("锁定的源码与工具", "Pinned sources and tools"))
    add_mode_arg(group)
    for key, name in REPOS.items():
        flags = [f"--{name}-commit"]
        if key in ("pypto_lib", "pypto_serving"):
            flags.append(f"--{name.removeprefix('pypto-')}-commit")
        group.add_argument(*flags, dest=key + "_commit", metavar="SHA", default=argparse.SUPPRESS)
    group.add_argument("--ptoas-version", default=argparse.SUPPRESS)
    for name in ("lib-dir", "pypto-src", "simpler-root", "ptoas-root"):
        group.add_argument("--" + name, type=Path, default=argparse.SUPPRESS)


def resolve_pins(args, config: dict) -> dict[str, str]:
    given = config.get("pins", {})
    if not isinstance(given, dict) or given.keys() - DEFAULT_PINS.keys():
        raise ValueError("Invalid pins section. See init-config.")
    pins = {**DEFAULT_PINS, **given}
    # Worker processes inherit the already resolved CLI/config precedence.
    if os.environ.get(_PINS_ENV):
        pins.update(json.loads(os.environ[_PINS_ENV]))
    for name in REPOS:
        value = str(getattr(args, name + "_commit", pins[name])).lower()
        if not re.fullmatch("[0-9a-f]{40}", value):
            raise ValueError(f"{name}: " + LOG.text("请使用完整的 40 位提交 SHA", "Provide a full 40-character Git SHA"))
        pins[name] = value
    pins["ptoas"] = str(getattr(args, "ptoas_version", pins["ptoas"])).removeprefix("v")
    if not re.fullmatch(r"\d+(\.\d+)+", pins["ptoas"]):
        raise ValueError("Invalid PTOAS version")
    return pins


def active_versions() -> dict:
    return json.loads(os.environ.get(_RESOLVED_ENV, "{}"))


def pinned_sources(*keys: str) -> dict[str, str]:
    pins = json.loads(os.environ.get(_PINS_ENV, "{}"))
    return {key: pins.get(key, DEFAULT_PINS[key]) for key in keys}


def compatible_sources(saved: dict | None, *keys: str) -> bool:
    # The first suite version predates the lock file. Only allow those
    # artifacts for the original, validated source combination.
    expected = pinned_sources(*keys)
    if saved is None:
        return all(expected[k] == _LEGACY_PINS[k] for k in keys)
    return saved == expected


def _git(root: Path, *cmd: str) -> str | None:
    if not root.is_dir():
        return None
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *cmd],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _detected_root(package: str) -> Path | None:
    spec = importlib.util.find_spec(package)
    if spec and spec.origin:
        return next((p for p in Path(spec.origin).resolve().parents if (p / ".git").exists()), None)
    return None


def _revision(path: Path | None, key: str, requested: str) -> dict:
    row = dict(path=str(path) if path else None, requested=requested, actual=None, status="missing")
    if path is None or not (path / ".git").exists():
        return row
    head = _git(path, "rev-parse", "HEAD")
    row.update(actual=head, status="mismatch")
    if not head:
        return row
    if key == "pypto_lib":
        # A PR checkout also contains the driver. Verify its effective imports
        # against the selected commit, keeping the real driver HEAD visible.
        if ((path / _MODEL_PATHS[0]).is_dir()
                and _git(path, "diff", "--quiet", requested, "HEAD", "--", *_MODEL_PATHS) is not None):
            row["tree"] = _git(path, "rev-parse", "HEAD:" + _MODEL_PATHS[0])
        else:
            return row
    elif head != requested:
        return row
    paths = _MODEL_PATHS if key == "pypto_lib" else (".",)
    changes = _git(path, "status", "--porcelain", "--ignore-submodules=all", "--", *paths)
    row["status"] = "ok" if changes == "" else "dirty"
    return row


def _get_source(name: str, commit: str, target: Path, source: Path | None) -> None:
    """Fetch exactly the requested revision into a new isolated directory."""
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"Refusing to replace existing checkout {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/hw-native-sys/{name}.git"
    if source and _git(source, "cat-file", "-e", f"{commit}^{{commit}}") is not None:
        url = str(source.resolve())
    LOG.info("VERSION", LOG.text("准备独立源码目录", "Preparing isolated checkout") + f"  {name}  {commit}  {target}")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        root = Path(tmp) / "repo"
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "fetch", "-q", "--no-tags", "--depth=1", url, commit], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "-q", "--detach", commit], check=True)
        root.rename(target)


def _assembler(root: Path | None, requested: str) -> dict:
    if root:
        executable = next((root / suffix for suffix in ("ptoas", "ptoas.sh", "bin/ptoas")
                           if (root / suffix).is_file() and os.access(root / suffix, os.X_OK)), None)
    else:
        executable = shutil.which("ptoas")
    row = dict(path=str(executable) if executable else None, requested=requested, actual=None, status="missing")
    if not executable:
        return row
    try:
        version = subprocess.check_output([str(executable), "--version"], stderr=subprocess.STDOUT, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        row["status"] = "unverified"
        return row
    match = re.search(r"\bptoas(?:\s+version)?\s+v?(\d+(?:\.\d+)+)", version, re.I)
    actual = match.group(1) if match else None
    row.update(actual=actual, status="ok" if requested == actual else "mismatch")
    return row


def _requirements(args, config: dict, wd: Path) -> set[str]:
    if args.command in ("init-config", "report"):
        return set()
    if getattr(args, "lowlat", False):
        return (set(REPOS) - {"pypto_serving"}) | (set() if args.command == "sync" else {"ptoas"})
    if args.command == "sync":
        return set(REPOS)
    required = {"pypto_lib", "pypto", "simpler", "pto_isa", "ptoas"}
    if args.command == "prepare":
        if args.skip_compile and not args.serving_precompile:
            required = set() if args.skip_prepack else {"pypto_lib", "pypto"}
        if not args.skip_prepack or args.serving_precompile:
            required.add("pypto_serving")
    elif args.command in ("accuracy", "run", "dump", "perf"):
        mode = getattr(args, "engram_mode", None) or config.get(args.command, {}).get("engram_mode")
        if args.command == "dump" or mode == "host-full":
            required.add("pypto_serving")
        if args.command in ("accuracy", "run"):
            dump = config.get("dump", {})
            question = getattr(args, "sample_question", None) or dump.get("sample_question")
            direct = getattr(args, "question_only", None) or dump.get("question_only", False)
            default = question_snapshot_dir(wd, question) if question and direct else config.get("paths", {}).get("snapshot_dir")
            snap = Path(args.snapshot_dir or default or wd / "snapshots/full_128k_r1")
            if (snap / "manifest.json").is_file():
                manifest = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
                if manifest.get("pool_geometry", {}).get("engram_mode") == "host-full":
                    required.add("pypto_serving")
        if args.command == "run":
            from scripts.v41_dspark_eval.serving_dump import snapshot_ready

            needs_dump = args.dump_if_missing and not snapshot_ready(snap, require_trace=not args.skip_accuracy)
            if (not args.skip_prepare or needs_dump
                    or (not args.skip_perf and config.get("perf", {}).get("engram_mode") == "host-full")):
                required.add("pypto_serving")
    elif args.command == "_perf_worker" and json.loads(args.request).get("engram_mode") == "host-full":
        required.add("pypto_serving")
    if getattr(args, "pypto_serving_commit", None) or (
        args.command == "doctor" and (getattr(args, "serving_dir", None) or config.get("paths", {}).get("serving_dir"))
    ):
        required.add("pypto_serving")
    return required


def configure_versions(args, config: dict, *, quiet: bool = False) -> dict:
    """Bind imports and record requested and actual versions before expensive work."""
    paths = config.get("paths", {})
    wd = Path(getattr(args, "workdir", None) or paths.get("workdir") or default_workdir()).resolve()
    sources = sources_dir(wd)
    required = _requirements(args, config, wd)
    sync = args.command == "sync"
    if not quiet:
        LOG.info("ENV", LOG.text("检查源码和编译工具", "Checking sources and build tools"))

    inherited = active_versions()
    mode = version_mode(args, config)
    latest = mode == "latest"
    lowlat = getattr(args, "lowlat", False)
    if inherited and (sync or mode != os.getenv(_MODE_ENV) or not os.getenv(_PINS_ENV)):
        raise ValueError("A worker cannot change or refresh the parent version selection")
    if latest and not inherited:
        if os.environ.get(_PINS_ENV):
            raise ValueError("Unexpected inherited pins without a verified parent environment")
        pins = resolve_pins(args, {"pins": _tracking_pins(sources, sync)})
    elif lowlat and not latest:
        pins = resolve_pins(args, {"pins": {
            "pypto_lib": "df1e7aa77fa069500d19f96abbbccd5cfbd6ba2a",
            "simpler": (SOURCE_ROOT / "scripts/v41_lowlat_eval/simpler.pin").read_text().strip(),
            "pto_isa": "0beeffddf404c17dc7ff26e88c3e90bee1e3413a",
        }})
    else:
        pins = resolve_pins(args, config)
    os.environ[_MODE_ENV] = mode
    if not quiet:
        LOG.info("VERSION", f"version_mode={mode}")

    def locate(field: str, env: str, fallback=None) -> Path | None:
        # Child imports must use the exact checkout chosen by the parent CLI.
        value = os.getenv(env) if inherited else None
        value = value or getattr(args, field, None) or paths.get(field) or os.getenv(env) or fallback
        return Path(value).expanduser().resolve() if value else None

    lib = locate("lib_dir", "V41_EVAL_LIB_ROOT", SOURCE_ROOT)
    pypto = locate("pypto_src", "PYPTO_SRC", _detected_root("pypto"))
    simpler = locate("simpler_root", "SIMPLER_ROOT", pypto / "runtime" if pypto else _detected_root("simpler"))
    serving = locate("serving_dir", "PYPTO_SERVING", default_serving_dir(wd) or _detected_root("pypto_serving"))
    assembler = locate("ptoas_root", "PTOAS_ROOT")
    selected = {}
    records = {}
    # PyPTO checks its own runtime/ against the native simpler extension.
    # Keep a separate pair for each alternative, even if only simpler changes.
    pair = sources / "pypto" / (pins["pypto"] + "-" + pins["simpler"])
    local_runtime = pypto / "runtime" if pypto else None
    runtime_head = (
        _git(local_runtime, "rev-parse", "HEAD")
        if local_runtime and (local_runtime / ".git").exists() else None
    )
    isolate = (
        _revision(pypto, "pypto", pins["pypto"])["status"] != "ok"
        or runtime_head not in (None, pins["simpler"])
        or _revision(simpler, "simpler", pins["simpler"])["status"] != "ok"
        or (sync and (not simpler or not (simpler / "build/pto-isa/.git").exists()))
    )
    if latest or (isolate and (sync or (pair / ".git").exists())):
        if sync and not (pair / ".git").exists():
            _get_source("pypto", pins["pypto"], pair, pypto)
        pypto = pair
        if sync and not (pair / "runtime/.git").exists():
            _get_source("simpler", pins["simpler"], pair / "runtime", simpler)
        simpler = pair / "runtime"
    if latest:
        tools = _tool_pins(pypto, simpler)
        if not sync and any(pins[k] != v for k, v in tools.items()):
            raise ValueError("Toolchain pins differ from the synchronized sources. Rerun sync.")
        pins.update(tools)
        target = sources / "pypto-lib" / pins["pypto_lib"]
        if sync and not (target / ".git").exists():
            _get_source("pypto-lib", pins["pypto_lib"], target, lib)
        lib = target
    for key, source in (
        ("pypto_lib", lib), ("pypto", pypto), ("simpler", simpler), ("pypto_serving", serving), ("pto_isa", None)
    ):
        commit = pins[key]
        if key == "pypto_serving" and lowlat:
            continue
        if key == "pypto_lib" and lowlat and not latest:
            # The driver no longer carries the frozen lowlat model.
            override = os.getenv("V41_LOWLAT_LIB_ROOT")
            source = Path(override).resolve() if override else sources / "pypto-lib" / commit
            if not override and not (source / ".git").exists() and args.command in ("sync", "prepare", "run"):
                _get_source("pypto-lib", commit, source, SOURCE_ROOT)
            if (any(_git(source, "rev-parse", "HEAD:" + path) != tree for path, tree in _LOWLAT_TREES.items())
                    or _git(source, "status", "--porcelain", "--", *_LOWLAT_TREES) != ""):
                raise ValueError("Fixed lowlat requires the original clean model and golden trees")
            selected[key] = source
            records[key] = dict(path=str(source), requested=commit, actual=_git(source, "rev-parse", "HEAD"),
                                status="ok", tree=_LOWLAT_TREES[_LOWLAT_MODEL])
            continue
        if key == "pto_isa":
            runtime = selected["simpler"]
            source = runtime / "build/pto-isa" if runtime else None
            target = source
            if runtime and (runtime / "pto_isa.pin").is_file():
                pinned = (runtime / "pto_isa.pin").read_text().strip()
                if pinned != commit and key in required:
                    raise ValueError(f"simpler/pto_isa.pin = {pinned}, requested {commit}")
        else:
            target = sources / REPOS[key] / commit
            if key in ("pypto", "simpler"):
                target = None
        record = _revision(source, key, commit)
        if record["status"] != "ok" and target is not None and (sync or (target / ".git").exists()):
            if sync and not (target / ".git").exists():
                if key == "pto_isa" and not target.is_relative_to(sources):
                    raise ValueError(f"Use the selected simpler checkout to prepare its managed ISA at {target}")
                _get_source(REPOS[key], commit, target, source)
            source = target
            record = _revision(source, key, commit)
        if latest and key in _TRACKED and record["actual"] != commit:
            record["status"] = "mismatch"
        selected[key], records[key] = source, record
    pypto = selected["pypto"]
    if (pypto and selected["simpler"] == (pypto / "runtime").resolve()
            and all(records[key]["status"] == "ok" for key in ("pypto", "simpler"))):
        recorded = _git(pypto, "rev-parse", "HEAD:runtime")
        if recorded and recorded != pins["simpler"]:
            records["pypto"]["runtime_gitlink"] = recorded
    records["ptoas"] = _assembler(assembler, pins["ptoas"])
    errors = []
    for key, row in records.items():
        status = row["status"]
        if key in inherited and (inherited[key].get("actual") != row.get("actual")
                                 or inherited[key].get("path") != row.get("path")):
            raise ValueError(f"{key} changed after the parent verified the environment")
        if status != "ok" and key in required:
            errors.append(key)
        if not quiet:
            name = REPOS.get(key, "PTOAS")
            actual = row["actual"] or "-"
            label = LOG.text("已匹配", "verified") if status == "ok" else {
                "missing": LOG.text("未找到", "missing"), "dirty": LOG.text("有本地修改", "dirty"),
                "mismatch": LOG.text("版本不符", "mismatch"), "unverified": LOG.text("未验证", "unverified"),
            }[status]
            note = ""
            if row.get("tree") and actual != row["requested"]:
                note = LOG.text("  模型源码一致，套件 ", "  same model sources, driver ") + actual[:12]
            elif actual != row["requested"]:
                note = LOG.text("  实际 ", "  found ") + actual[:12]
            LOG.info("VERSION", f"{name:<14}  {row['requested'][:12]:<12}  {label}{note}")
    if errors:
        raise ValueError(", ".join(errors) + LOG.text(
            " 未匹配锁定版本。请检查源码路径及本地修改，或运行 sync 准备指定提交，再按安装指南构建。",
            " failed version checks. Verify checkout paths and local changes, or run sync and build the selected sources.",
        ))

    for key, env in (("pypto_lib", "V41_EVAL_LIB_ROOT"), ("pypto", "PYPTO_SRC"), ("simpler", "SIMPLER_ROOT"),
                     ("pypto_serving", "PYPTO_SERVING"), ("pto_isa", "PTO_ISA_ROOT")):
        if selected.get(key):
            os.environ[env] = str(selected[key])
    if assembler:
        os.environ["PTOAS_ROOT"] = str(assembler)
    if hasattr(args, "serving_dir") and selected.get("pypto_serving"):
        args.serving_dir = selected["pypto_serving"]
    # Internal compile and perf workers do not receive the outer --workdir.
    os.environ["V41_EVAL_SOURCES"] = str(sources)
    os.environ[_PINS_ENV] = json.dumps(pins, sort_keys=True)
    bootstrap_python_paths(selected.get("pypto_serving"))
    # The a64853f2 A5 host runtime exports Calendar contract v2 while its
    # runtime-builder metadata still advertises v1. Align the local Python
    # descriptor with the binary selected by this fixed PR2198 pair.
    if pins.get("simpler", "").startswith("a64853f2"):
        try:
            from simpler_setup import runtime_builder

            runtime_builder._A5_CALENDAR_HOST_CONTRACT_VERSION = 2
        except ImportError:
            pass
    if not sync:
        for name, key in (("pypto", "pypto"), ("simpler", "simpler"), ("simpler_setup", "simpler"),
                          ("pypto_serving", "pypto_serving")):
            if key in required and _detected_root(name) != selected[key]:
                raise ValueError(f"{name} import path disagrees with {selected[key]}")
        if "simpler" in required:
            try:
                from pypto.runtime.runtime_pin import RuntimePinWarning, check_runtime_pin
                from pypto import pypto_core

                # PyPTO suggests switching back to its gitlink. Only replace
                # that advisory when the operator selected this exact runtime.
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", category=RuntimePinWarning,
                        message=rf"runtime/ is at {pins['simpler'][:12]} but this PyPTO commit pins ",
                    )
                    status = check_runtime_pin()
            except ImportError as exc:
                raise ValueError(LOG.text("请构建锁定的 PyPTO 与 simpler 版本。", "Build the pinned PyPTO and simpler. ")
                                 + str(exc)) from exc
            if status.installed != pins["simpler"]:
                raise ValueError(f"simpler native extension {status.installed}, requested {pins['simpler']}. "
                                 "Rebuild the selected runtime.")
            if not Path(pypto_core.__file__).resolve().is_relative_to(selected["pypto"]):
                raise ValueError("pypto_core does not belong to the selected source checkout")
            if not quiet:
                LOG.info("CHECK", LOG.text("simpler 原生扩展与源码一致", "Native simpler extension matches its source"))
            recorded = records["pypto"].get("runtime_gitlink")
            if recorded and not quiet:
                LOG.info("VERSION", LOG.text(
                    f"PyPTO 记录的 runtime 为 {recorded[:12]}，本次使用独立锁定的 simpler {status.installed[:12]}。",
                    f"PyPTO records runtime {recorded[:12]}. Using the separately pinned simpler {status.installed[:12]}.",
                ))
            records["simpler"]["native_commit"] = status.installed
            records["simpler"]["extension_path"] = status.extension_path
            records["pypto"]["extension_path"] = str(Path(pypto_core.__file__).resolve())
            build = selected["simpler"] / "build/lib/pto_isa_build.json"
            if build.is_file():
                info = json.loads(build.read_text(encoding="utf-8"))
                active = info.get("runtime_artifacts", {}).get("a5/onboard/host_build_graph", info)
                compiled = active.get("actual_checkout_commit")
                if compiled and compiled != pins["pto_isa"]:
                    raise ValueError(f"Rebuild simpler. A5 runtime was built with PTO ISA {compiled}")
    if sync and latest:
        _save_lock(sources, pins)
    os.environ[_RESOLVED_ENV] = json.dumps(records, sort_keys=True)
    return records


def test_versions() -> None:
    """Exercise exact local revision selection without changing branches or fetching over the network."""
    from unittest import TestCase
    from unittest.mock import patch

    check = TestCase()
    with patch.dict(os.environ), tempfile.TemporaryDirectory() as tmp:
        for var in (_PINS_ENV, _MODE_ENV, _RESOLVED_ENV):
            os.environ.pop(var, None)
        args = argparse.Namespace()
        assert version_mode(args, {}) == "latest"
        assert version_mode(args, {"pins": DEFAULT_PINS}) == "fixed"
        assert version_mode(args, {"version_mode": "latest", "pins": DEFAULT_PINS}) == "latest"
        os.environ[_MODE_ENV] = "fixed"
        assert version_mode(args, {"version_mode": "latest"}) == "fixed"
        args.version_mode = "latest"
        assert version_mode(args, {}) == "latest"
        with check.assertRaises(ValueError):
            version_mode(argparse.Namespace(version_mode="latest", pypto_commit="a" * 40), {})
        sources = Path(tmp)
        with check.assertRaises(ValueError):
            _tracking_pins(sources, False)
        first = {k: digit * 40 for k, digit in zip(_TRACKED, "abc", strict=True)}
        second = dict(first, simpler="d" * 40)
        for heads in (first, second):
            def main_ref(cmd, **kwargs):
                assert cmd[:3] == ["git", "ls-remote", "--exit-code"] and cmd[-1] == "refs/heads/main"
                key = next(k for k in heads if cmd[-2] == f"https://github.com/hw-native-sys/{REPOS[k]}.git")
                return heads[key] + "\trefs/heads/main\n"

            with patch.object(subprocess, "check_output", side_effect=main_ref) as git:
                resolved = _tracking_pins(sources, True)
                assert resolved == heads and git.call_count == 3
                _save_lock(sources, {**DEFAULT_PINS, **resolved})
                saved = _tracking_pins(sources, False)
                assert saved == {**DEFAULT_PINS, **heads} and git.call_count == 3
        with patch.object(subprocess, "check_output", return_value="bad HEAD"), check.assertRaises(ValueError):
            _tracking_pins(sources, True)
        (sources / "latest.json").write_text("{}")
        with check.assertRaises(ValueError):
            _tracking_pins(sources, False)
        (sources / "toolchain").mkdir()
        (sources / "toolchain/versions.env").write_text("PTOAS_VERSION=v0.81\n")
        (sources / "pto_isa.pin").write_text("f" * 40)
        assert _tool_pins(sources, sources) == {"ptoas": "0.81", "pto_isa": "f" * 40}
        (sources / "pto_isa.pin").write_text("main")
        with check.assertRaises(ValueError):
            _tool_pins(sources, sources)

    with patch.dict(os.environ):
        os.environ.pop(_PINS_ENV, None)
        requested = {"pins": {"simpler": "a" * 40}}
        assert resolve_pins(argparse.Namespace(), requested)["simpler"] == "a" * 40
        assert resolve_pins(argparse.Namespace(simpler_commit="b" * 40), requested)["simpler"] == "b" * 40
        assert not compatible_sources(None, "simpler")
        current = (DEFAULT_PINS["pypto"], DEFAULT_PINS["simpler"])
        legacy = (_LEGACY_PINS["pypto"], _LEGACY_PINS["simpler"])
        assert current in WORKER_CAPACITY_PAIRS and current not in LEGACY_ALIGNMENT_PAIRS
        assert _PREVIOUS_PAIR in WORKER_CAPACITY_PAIRS & LEGACY_ALIGNMENT_PAIRS
        assert legacy in LEGACY_ALIGNMENT_PAIRS and legacy not in WORKER_CAPACITY_PAIRS
        assert _PR2198_PAIR in TEXT_ONLY_PAIRS
        assert _PR2198_PAIR not in WORKER_CAPACITY_PAIRS | LEGACY_ALIGNMENT_PAIRS
        assert _FEEEF_PAIR in TEXT_ONLY_PAIRS
        keys = ("pypto_lib", "pypto_serving")
        defaults = pinned_sources(*keys)
        assert compatible_sources(defaults, *keys)
        assert not compatible_sources(None, *keys)
        os.environ[_PINS_ENV] = json.dumps(_LEGACY_PINS)
        assert compatible_sources(None, *keys, "simpler")
        assert not compatible_sources(defaults, *keys)
        os.environ[_PINS_ENV] = json.dumps({**_LEGACY_PINS, "pypto_serving": "0" * 40})
        assert not compatible_sources(None, "pypto_lib", "pypto_serving")
        os.environ.pop(_PINS_ENV)
        for invalid in ("main", "HEAD", "", "01234567"):
            try:
                resolve_pins(argparse.Namespace(pypto_commit=invalid), {})
            except ValueError:
                pass
            else:
                raise AssertionError(f"Invalid version accepted: {invalid}")

    with tempfile.TemporaryDirectory() as tmp, patch.object(LOG, "info"):
        source, dest = Path(tmp) / "test", Path(tmp) / "selected"
        subprocess.run(["git", "init", "-q", str(source)], check=True)
        target = source / _MODEL_PATHS[0] / "kernel.py"
        target.parent.mkdir(parents=True)
        for content in ("one", "two"):
            target.write_text(content)
            subprocess.run(["git", "-C", str(source), "add", "."], check=True)
            subprocess.run([
                "git", "-C", str(source), "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
                "-c", "commit.gpgsign=false", "commit", "-qm", content,
            ], check=True)
        pin = _git(source, "rev-parse", "HEAD^")
        head = _git(source, "rev-parse", "HEAD")
        assert pin and _revision(source, "pypto_lib", pin)["status"] == "mismatch"
        _get_source("pypto-lib", pin, dest, source)
        assert _revision(dest, "pypto_lib", pin)["status"] == "ok"
        assert _git(source, "rev-parse", "HEAD") == head
        (dest / target.relative_to(source)).write_text("changed")
        assert _revision(dest, "pypto_lib", pin)["status"] == "dirty"
