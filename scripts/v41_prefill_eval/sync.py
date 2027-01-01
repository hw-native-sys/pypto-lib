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


def sync(workdir, build=False):
    root = workdir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with ThreadPoolExecutor(max_workers=len(TRACKED)) as pool:
            pins = dict(zip(TRACKED, pool.map(main_head, TRACKED)))
        # PyPTO's native revision check resolves its own runtime/ directory.
        # A change to either main therefore selects a new build directory.
        pair = root / "pypto" / f"{pins['pypto']}-{pins['simpler']}"
        paths = {
            "pypto_lib": checkout("pypto_lib", pins["pypto_lib"], root / "pypto-lib" / pins["pypto_lib"]),
            "pypto": checkout("pypto", pins["pypto"], pair),
            "simpler": checkout("simpler", pins["simpler"], pair / "runtime"),
        }
        if patch := compiler_patch(pair, pins["pypto"]):
            pins["init_memref_patch"] = patch
        pins.update(tools(pair, paths["simpler"]))
        paths["pto_isa"] = checkout("pto_isa", pins["pto_isa"], paths["simpler"] / "build/pto-isa")
        assembler = Path(os.getenv("PTOAS_ROOT") or f"/usr/local/ptoas/{pins['ptoas']}").resolve()
        if build:
            check_assembler(assembler, pins["ptoas"])
            subprocess.run(
                ["bash", Path(__file__).with_name("build-toolchain.sh"), pair],
                env={**os.environ, "PTOAS_ROOT": str(assembler), "GIT_TERMINAL_PROMPT": "0"}, check=True,
            )
            for name, path in paths.items():
                verify(path, pins[name], patch if name == "pypto" else None)

        with tempfile.TemporaryDirectory(dir=root) as temp:
            selected = Path(temp) / "latest.json"
            shell = Path(temp) / "resolved.sh"
            selected.write_text(json.dumps(pins, sort_keys=True, indent=2) + "\n")
            shell.write_text(environment(paths, assembler))
            shell.replace(root / shell.name)
            selected.replace(root / selected.name)
        return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True, help="Private prefill source and build cache")
    parser.add_argument("--build", action="store_true", help="Build and verify A5 binaries on CPU")
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(sync(args.workdir, args.build), sort_keys=True))


if __name__ == "__main__":
    main()
