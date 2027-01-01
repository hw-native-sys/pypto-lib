# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select the three upstream main branches once and optionally build an isolated A5 toolchain."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

UPSTREAM = "https://github.com/hw-native-sys"
TRACKED = ("pypto_lib", "pypto", "simpler")
MAIN = "refs/heads/main"
PIN_KEYS = ("pypto_lib", "pypto", "simpler", "pto_isa", "ptoas")
INIT_MEMREF = "src/ir/transforms/init_memref.cpp"
INIT_PATCH = Path(__file__).resolve().parent / "patches/init_memref.patch"
INIT_ORIGINAL = "e3afc70b6218d8c65e7741f5ffe4c56d242279c63b16fa1e0dd29783d8c5b882"
INIT_PATCHED = "16bce25f080275336bd80d4cebcab002b912db226acd682feca3592bbec41560"
INIT_DIGEST = "570a09ce700c227a7abc4cffeac10dfb0c4c245540df26a1b65985aeccccdf93"


def git(*args, cwd=None):
    return subprocess.check_output(
        ["git", *args], cwd=cwd, text=True, timeout=300, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    ).rstrip("\n")


def url(name):
    return f"{UPSTREAM}/{name.replace('_', '-')}.git"


def main_head(name):
    fields = git("ls-remote", "--exit-code", url(name), MAIN).split()
    if len(fields) != 2 or fields[1] != MAIN or not re.fullmatch("[0-9a-f]{40}", fields[0]):
        raise ValueError(f"Invalid main revision for {name}")
    return fields[0]


def compiler_patch(path, sha):
    """Select the return-type remap only for the exact affected compiler source."""
    if not git("ls-tree", sha, "--", INIT_MEMREF, cwd=path):
        return None
    original = subprocess.check_output(["git", "cat-file", "blob", f"{sha}:{INIT_MEMREF}"], cwd=path)
    if sha256(original).hexdigest() != INIT_ORIGINAL:
        return None
    if sha256(INIT_PATCH.read_bytes()).hexdigest() != INIT_DIGEST:
        raise ValueError("Unexpected InitMemRef patch")
    return INIT_DIGEST


def verify(path, sha, init_memref_patch=None):
    if path.is_symlink() or not (path / ".git").is_dir() or git("rev-parse", "HEAD", cwd=path) != sha:
        raise ValueError(f"Required a clean checkout of {sha} at {path}")
    # Simpler is selected and checked as a standalone repository. Keep other Git
    # dependencies and the entire index in scope when accepting the compiler patch.
    scope = ("--ignore-submodules=none", "--", ".", ":(exclude)runtime") if init_memref_patch else (
        "--ignore-submodules=all",
    )
    status = git("status", "--porcelain", "-z", "--untracked-files=normal", *scope, cwd=path)
    if init_memref_patch is None:
        if status:
            raise ValueError(f"Required a clean checkout of {sha} at {path}")
        return
    source = path / INIT_MEMREF
    if (status != f" M {INIT_MEMREF}\0" or git("diff", "--cached", "--name-only", "--ignore-submodules=none", cwd=path)
            or init_memref_patch != compiler_patch(path, sha)
            or source.is_symlink() or not source.is_file() or source.stat().st_mode & 0o111
            or sha256(source.read_bytes()).hexdigest() != INIT_PATCHED):
        raise ValueError("Expected only the verified InitMemRef patch")


def checkout(name, sha, path):
    """Publish only a complete checkout. Never switch an existing tree in place."""
    if not (path / ".git").exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            staging = Path(temp) / "repo"
            git("init", "-q", staging)
            git("fetch", "-q", "--no-tags", "--depth=1", url(name), sha, cwd=staging)
            git("checkout", "-q", "--detach", sha, cwd=staging)
            staging.rename(path)
    patch = compiler_patch(path, sha) if name == "pypto" else None
    source = path / INIT_MEMREF
    if patch and source.is_file() and sha256(source.read_bytes()).hexdigest() == INIT_ORIGINAL:
        verify(path, sha)
        git("apply", INIT_PATCH, cwd=path)
    verify(path, sha, patch)
    return path


def tools(pypto, simpler):
    versions = (pypto / "toolchain/versions.env").read_text()
    ptoas = re.findall(r"^PTOAS_VERSION=(.*)$", versions, re.M)
    isa = (simpler / "pto_isa.pin").read_text().strip()
    if (len(ptoas) != 1 or not re.fullmatch(r"v?[0-9]+(?:\.[0-9]+)+", ptoas[0])
            or not re.fullmatch("[0-9a-f]{40}", isa)):
        raise ValueError("Invalid PyPTO toolchain/versions.env or Simpler pto_isa.pin")
    return {"pto_isa": isa, "ptoas": ptoas[0].removeprefix("v")}


def validate_pins(pins):
    """Validate an explicit source lock before touching the cache."""
    if not isinstance(pins, dict):
        raise ValueError("Fixed prefill mode requires a JSON object of source pins")
    unknown = set(pins) - set(PIN_KEYS)
    if unknown:
        raise ValueError("Unknown prefill source pin(s): " + ", ".join(sorted(unknown)))
    missing = set(TRACKED) - set(pins)
    if missing:
        raise ValueError("Fixed prefill mode is missing: " + ", ".join(sorted(missing)))
    result = {key: str(pins[key]).lower() for key in TRACKED}
    for key, value in result.items():
        if not re.fullmatch("[0-9a-f]{40}", value):
            raise ValueError(f"{key}: provide a full 40-character Git SHA")
    if "pto_isa" in pins:
        result["pto_isa"] = str(pins["pto_isa"]).lower()
        if not re.fullmatch("[0-9a-f]{40}", result["pto_isa"]):
            raise ValueError("pto_isa: provide a full 40-character Git SHA")
    if "ptoas" in pins:
        result["ptoas"] = str(pins["ptoas"]).removeprefix("v")
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", result["ptoas"]):
            raise ValueError("Invalid PTOAS version")
    return result


def check_assembler(root, version):
    for name in ("ptoas", "ptoas.sh", "bin/ptoas"):
        exe = root / name
        if exe.is_file() and os.access(exe, os.X_OK):
            output = subprocess.check_output([exe, "--version"], stderr=subprocess.STDOUT, text=True, timeout=20)
            found = re.search(r"\bptoas(?:\s+version)?\s+v?([0-9]+(?:\.[0-9]+)+)", output, re.I)
            if found and found[1] == version:
                return
            break
    raise ValueError(f"Set PTOAS_ROOT to a working PTOAS {version} installation")


def environment(paths, assembler):
    runtime = paths["simpler"]
    exports = {
        "PREFILL_PTO_LIB": paths["pypto_lib"],
        "PYPTO_ROOT": paths["pypto"],
        "SIMPLER_ROOT": runtime,
        "PTOAS_ROOT": assembler,
        "PTO_ISA_ROOT": paths["pto_isa"],
        "PREFILL_PTO_PYTHON": runtime / ".venv/bin/python",
    }
    script = "".join(f"export {key}={shlex.quote(str(path))}\n" for key, path in exports.items())
    return script + (
        'unset PYPTO_SKIP_RUNTIME_PIN_CHECK\n'
        'export PATH="$PTOAS_ROOT/bin:$PATH"\n'
        'export PYTHONPATH="$PYPTO_ROOT/python:$SIMPLER_ROOT:$SIMPLER_ROOT/python:$PTOAS_ROOT:'
        '$PREFILL_PTO_LIB${PYTHONPATH:+:$PYTHONPATH}"\n'
    )


def sync(workdir, build=False, pins=None):
    root = workdir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        explicit = None if pins is None else validate_pins(pins)
        if explicit is None:
            with ThreadPoolExecutor(max_workers=len(TRACKED)) as pool:
                selected = dict(zip(TRACKED, pool.map(main_head, TRACKED)))
        else:
            selected = {key: explicit[key] for key in TRACKED}
        # PyPTO's native revision check resolves its own runtime/ directory.
        # A change to either main therefore selects a new build directory.
        pair = root / "pypto" / f"{selected['pypto']}-{selected['simpler']}"
        paths = {
            "pypto_lib": checkout("pypto_lib", selected["pypto_lib"], root / "pypto-lib" / selected["pypto_lib"]),
            "pypto": checkout("pypto", selected["pypto"], pair),
            "simpler": checkout("simpler", selected["simpler"], pair / "runtime"),
        }
        if patch := compiler_patch(pair, selected["pypto"]):
            selected["init_memref_patch"] = patch
        derived = tools(pair, paths["simpler"])
        for key in ("pto_isa", "ptoas"):
            if explicit is not None and key in explicit and explicit[key] != derived[key]:
                raise ValueError(f"Fixed {key} pin disagrees with the selected PyPTO/Simpler checkout")
        selected.update(derived)
        paths["pto_isa"] = checkout("pto_isa", selected["pto_isa"], paths["simpler"] / "build/pto-isa")
        assembler = Path(os.getenv("PTOAS_ROOT") or f"/usr/local/ptoas/{selected['ptoas']}").resolve()
        if build:
            check_assembler(assembler, selected["ptoas"])
            subprocess.run(
                ["bash", Path(__file__).with_name("build-toolchain.sh"), pair],
                env={**os.environ, "PTOAS_ROOT": str(assembler), "GIT_TERMINAL_PROMPT": "0"}, check=True,
            )
            for name, path in paths.items():
                verify(path, selected[name], patch if name == "pypto" else None)

        with tempfile.TemporaryDirectory(dir=root) as temp:
            lock_file = Path(temp) / "latest.json"
            shell = Path(temp) / "resolved.sh"
            lock_file.write_text(json.dumps(selected, sort_keys=True, indent=2) + "\n")
            shell.write_text(environment(paths, assembler))
            shell.replace(root / shell.name)
            lock_file.replace(root / "latest.json")
        return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True, help="Private prefill source and build cache")
    parser.add_argument("--build", action="store_true", help="Build and verify A5 binaries on CPU")
    parser.add_argument("--pins-file", type=Path, help="JSON file containing fixed source pins")
    parser.add_argument("--version-mode", choices=("latest", "fixed"), default=None)
    parser.add_argument("--pypto-lib-commit", dest="pypto_lib_commit")
    parser.add_argument("--pypto-commit", dest="pypto_commit")
    parser.add_argument("--simpler-commit", dest="simpler_commit")
    parser.add_argument("--pto-isa-commit", dest="pto_isa_commit")
    parser.add_argument("--ptoas-version", dest="ptoas_version")
    args = parser.parse_args()
    os.umask(0o077)
    pins = None
    if args.pins_file:
        pins = json.loads(args.pins_file.read_text())
        pins = pins.get("pins", pins)
    for key in ("pypto_lib", "pypto", "simpler", "pto_isa", "ptoas"):
        attr = key + ("_commit" if key != "ptoas" else "_version")
        value = getattr(args, attr)
        if value is not None:
            pins = dict(pins or {})
            pins[key] = value
    if args.version_mode == "latest" and pins:
        parser.error("Use --version-mode fixed with explicit source pins")
    if args.version_mode == "fixed" and not pins:
        parser.error("Fixed mode requires --pins-file or explicit source pins")
    print(json.dumps(sync(args.workdir, args.build, pins), sort_keys=True))


if __name__ == "__main__":
    main()
