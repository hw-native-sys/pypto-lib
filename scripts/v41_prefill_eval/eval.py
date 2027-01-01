# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the EP8 prefill matrix with the shared natural prompts and independent input histories."""

from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from board import capture, replay
from common.prompt_bank import check_tokenizer, verify_bank
from provision import DEEPINFER, HERE, ORDER, case_dir, deepinfer, git, natural_case, provision
from publish import BEIJING, render, versions
import sync


def today():
    return datetime.now(BEIJING).date().isoformat()


def path(name):
    value = Path(os.environ[name])
    if not value.is_absolute() or not value.exists():
        raise ValueError(f"Expected an existing absolute path in {name}")
    return value


def activate(work):
    # Freeze the shell environment under this run before any queued worker can see it.
    result = subprocess.check_output(["bash", "-ec", 'source "$1"; env -0', "bash", work / "resolved.sh"])
    for entry in os.fsdecode(result).split("\0"):
        key, _, value = entry.partition("=")
        if key in {
            "PREFILL_PTO_LIB",
            "PREFILL_PTO_PYTHON",
            "PYPTO_ROOT",
            "SIMPLER_ROOT",
            "PTOAS_ROOT",
            "PTO_ISA_ROOT",
            "PYTHONPATH",
            "PATH",
        }:
            os.environ[key] = value


def check(work):
    pins = versions(work)
    manifest = verify_bank(work / "real-di")
    check_tokenizer(manifest, path("PREFILL_CHECKPOINT") / "tokenizer.json")
    if pins["driver"] != git(HERE, "rev-parse", "HEAD") or pins["deepinfer"] != DEEPINFER:
        raise ValueError("Driver or reference changed")
    if pins["date"] != today():
        raise ValueError("Start a new run for today's measurements")
    for key, name in (
        ("pypto_lib", "PREFILL_PTO_LIB"),
        ("pypto", "PYPTO_ROOT"),
        ("simpler", "SIMPLER_ROOT"),
        ("pto_isa", "PTO_ISA_ROOT"),
    ):
        sync.verify(path(name), pins[key], pins.get("init_memref_patch") if key == "pypto" else None)
    sync.check_assembler(path("PTOAS_ROOT"), pins["ptoas"])
    deepinfer(path("PREFILL_DI_SOURCE"))
    index = "model.safetensors.index.json"
    linked = work / "real-di/checkpoint-engram-div4" / index
    if not linked.samefile(path("PREFILL_CHECKPOINT") / index):
        raise ValueError("Checkpoint changed since preparation")
    path("PREFILL_DI_PYTHON")
    for name in ("PREFILL_CANN_ENV", "PREFILL_DI_ENV"):
        if os.environ.get(name):
            path(name)
    path("PREFILL_PTO_PYTHON")
    if not shutil.which("task-submit"):
        raise RuntimeError("This deployment requires task-submit")


def prepare(work, cache, dataset_dir=None, source_pins=None):
    """Resolve all upstream heads once. Never reuse a prior run or a stale source selection."""
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError(f"Expected a fresh work directory: {work}")
    pins = sync.sync(cache, build=True, pins=source_pins)
    shutil.copy2(cache / "resolved.sh", work)
    activate(work)
    lib = path("PREFILL_PTO_LIB")
    manifest = lib / ".github/scripts/perf_cases.json"
    # The case registry has operator cases. This sweep uses a separate whole-model contract.
    pins.update(
        date=today(),
        driver=git(HERE, "rev-parse", "HEAD"),
        deepinfer=DEEPINFER,
        pypto_runtime_pin=git(path("PYPTO_ROOT"), "rev-parse", "HEAD:runtime"),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        version_mode="fixed" if source_pins is not None else "latest",
    )
    if provision(work, lib, pins["pypto_lib"], path("PREFILL_CHECKPOINT")):
        pins["writer_16k_driver"] = pins["driver"]
        print("16K CP1 replay uses the staged slot writer at the local capacity boundary.", flush=True)
    (work / "versions.json").write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    options = ["--dataset-dir", dataset_dir] if dataset_dir is not None else []
    cpu(work, path("PREFILL_PTO_PYTHON"), HERE / "accuracy.py", "prepare", *options)
    pins = versions(work)
    check(work)
    print(json.dumps(pins, indent=2), flush=True)


def cpu(work, *command, log=None, **extra):
    print("CPU", *command, flush=True)
    opts = dict(cwd=work, env={**os.environ, **extra}, check=True)
    if not log:
        subprocess.run(command, **opts)
    else:
        with (work / log).open("w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, **opts)


def compile_cases(work, sizes):
    for n in sizes:
        case = case_dir(work, n)
        if not (case / "binaries-ready").exists():
            cpu(case, "bash", "prepare.sh", log="prepare.log")


def stage(work):
    root = path("PREFILL_STAGE_ROOT")
    if shutil.disk_usage(root).free < 325 << 30:
        raise RuntimeError("Not enough space for shared expert banks")
    model = case_dir(work, 4096) / "src/models/deepseek_v4_1_flash"
    for program in ("stage_remaining", "pack_experts", "pack_shared"):
        cpu(
            work,
            path("PREFILL_PTO_PYTHON"),
            "-u",
            f"real-di/{program}.py",
            log=f"{program}.log",
            PYTHONPATH=f"{model}:{os.environ['PYTHONPATH']}",
        )


def report(work):
    for name in ("check_pairs.py", "compare.py", "summarize-deepinfer-megamoe.py"):
        cpu(work, path("PREFILL_PTO_PYTHON"), name)
    body = render(work, include_inputs=True)
    (work / "result.md").write_text(body + "\n")
    print(body)


def source_pins(args):
    """Return explicit pins, or None to preserve latest-branch tracking."""
    pins = None
    if args.pins_file:
        raw = json.loads(args.pins_file.read_text(encoding="utf-8"))
        raw = raw.get("pins", raw)
        if not isinstance(raw, dict):
            raise ValueError("--pins-file must contain a JSON object")
        pins = {key: raw[key] for key in sync.PIN_KEYS if key in raw}
    for key in sync.PIN_KEYS:
        attr = key + ("_commit" if key != "ptoas" else "_version")
        value = getattr(args, attr)
        if value is not None:
            pins = dict(pins or {})
            pins[key] = value
    if args.version_mode == "latest" and pins:
        raise ValueError("Use --version-mode fixed with explicit source pins")
    if args.version_mode == "fixed" and not pins:
        raise ValueError("Fixed mode requires --pins-file or explicit source pins")
    return None if not pins else sync.validate_pins(pins)


def execute(args):
    work = args.workdir.resolve()
    action = args.action
    locked_pins = source_pins(args) if action in ("run", "prepare") else None
    if action in ("run", "prepare"):
        prepare(work, args.sources, args.dataset_dir, locked_pins)
    else:
        activate(work)
        check(work)
    if action in ("run", "compile"):
        compile_cases(work, args.tokens)
    if action in ("run", "stage"):
        stage(work)
    if action in ("run", "capture"):
        for n in args.tokens:
            capture(work, n)
    if action in ("run", "replay"):
        for n in args.tokens:
            replay(work, n)
    if action in ("accuracy", "run"):
        separate = work / "natural"
        if not separate.exists():
            natural_case(work)
        compile_cases(separate, (4096,))
        case = case_dir(separate, 4096)
        build = Path((case / "build-dir").read_text().strip()).resolve(strict=True)
        (kernel,) = (build / "next_levels").glob("*/kernel_config.py")
        if not build.is_relative_to(case) or "force_prefill_physical_routes" in kernel.read_text():
            raise ValueError("The accuracy graph must use natural expert IDs")
        if not (separate / "real-di/lookup/map.pt").is_file():
            cpu(separate, "bash", "real-di/prepare_lookup.sh", log="lookup.log")
        capture(separate, 4096, natural=True)
        if args.continuation_command:
            os.environ["PREFILL_HANDOFF"] = str((case / "prefill-handoff.pt").resolve())
        replay(separate, 4096)
        if args.continuation_command:
            continuation = args.continuation or (separate / "continuation.json")
            handoff = case / "prefill-handoff.pt"
            env = {
                **os.environ,
                "PREFILL_WORKDIR": str(separate.resolve()),
                "PREFILL_HANDOFF": str(handoff.resolve()),
                "PREFILL_CONTINUATION_OUT": str(continuation.resolve()),
            }
            subprocess.run(args.continuation_command, cwd=separate, env=env, shell=True, check=True)
    if action in ("accuracy", "run", "report"):
        command = [path("PREFILL_PTO_PYTHON"), HERE / "accuracy.py", "check"]
        if args.continuation is not None:
            command.extend(("--continuation", args.continuation))
        cpu(work, *command)
    if action in ("run", "report"):
        report(work)


def main():
    os.umask(0o077)
    for var in ("PYTHONOPTIMIZE", "PYPTO_SKIP_RUNTIME_PIN_CHECK", "TASK_DEVICE"):
        os.environ.pop(var, None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "patch-deepinfer",
            "prepare",
            "compile",
            "stage",
            "capture",
            "replay",
            "accuracy",
            "report",
            "run",
        ),
    )
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--sources", type=Path, help="Private source/build cache for prepare and run")
    parser.add_argument("--pins-file", type=Path, help="JSON file containing fixed source pins")
    parser.add_argument("--version-mode", choices=("latest", "fixed"), default=None)
    parser.add_argument("--pypto-lib-commit", dest="pypto_lib_commit")
    parser.add_argument("--pypto-commit", dest="pypto_commit")
    parser.add_argument("--simpler-commit", dest="simpler_commit")
    parser.add_argument("--pto-isa-commit", dest="pto_isa_commit")
    parser.add_argument("--ptoas-version", dest="ptoas_version")
    parser.add_argument("--tokens", type=int, nargs="+", choices=ORDER)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="Absolute path to a mirror of the pinned prompts. Defaults to the shared release.",
    )
    parser.add_argument(
        "--continuation",
        type=Path,
        help="Same-Prefill-KV Decode continuation.json for accuracy and run.",
    )
    parser.add_argument(
        "--continuation-command",
        help="Command that consumes PREFILL_HANDOFF and writes PREFILL_CONTINUATION_OUT.",
    )
    args = parser.parse_args()
    if args.dataset_dir is not None and (
        args.action not in ("prepare", "run")
        or not args.dataset_dir.is_absolute()
        or not args.dataset_dir.is_dir()
    ):
        parser.error("--dataset-dir requires prepare or run and an absolute dataset directory")
    if args.action == "patch-deepinfer":
        deepinfer(path("PREFILL_DI_SOURCE"), patch=True)
        return
    if args.workdir is None or (args.action in ("prepare", "run") and not args.sources):
        parser.error("provide --workdir and, for new runs, --sources")
    if args.tokens and args.action not in ("compile", "capture", "replay"):
        parser.error("--tokens is only available for compile, capture and replay")
    args.tokens = args.tokens or ORDER
    if len(set(args.tokens)) != len(args.tokens):
        parser.error("duplicate token count")
    work = args.workdir.resolve()
    work.parent.mkdir(parents=True, exist_ok=True)
    with work.with_name(work.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args)


if __name__ == "__main__":
    main()
