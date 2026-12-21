# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare isolated model copies and a reduced Engram metadata view for EP8 prefill."""

import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
DEEPINFER = "68f0edbe7f273b2465303b014a5b763b0d3643df"
VENDORS = ("DeepEP-Ascend", "DeepGEMM-Ascend", "DeepSelect", "FlashMLA")
# The first capture also exports the 40-layer bank required by every other case.
ORDER = (4096, 2048, 8192, 16384, 32768)


def git(path, *args):
    return subprocess.check_output(["git", *args], cwd=path, text=True).strip()


def deepinfer(source, patch=False):
    """Apply patches once before building. Subsequent runs check the pinned producer."""
    if git(source, "rev-parse", "HEAD") != DEEPINFER:
        raise ValueError(f"Expected DeepInfer {DEEPINFER}")
    targets = [(source, "deepinfer")]
    for vendor in VENDORS:
        repo = source / "vendor" / vendor
        expected = git(source, "rev-parse", f"HEAD:vendor/{vendor}")
        if git(repo, "rev-parse", "HEAD") != expected:
            raise ValueError(f"Incorrect DeepInfer submodule {vendor}")
        targets.append((repo, vendor))
    for repo, name in targets:
        options = [] if patch else ["--reverse"]
        git(repo, "apply", "--check", *options, HERE / "patches" / f"{name}.patch")
    if patch:
        for repo, name in targets:
            git(repo, "apply", HERE / "patches" / f"{name}.patch")
        shutil.copy2(HERE / "patches/_flashmla_audit.py", source / "deepinfer/model_executor/layers")


def case_dir(work, n):
    return work / ("pypto-real-4k" if n == 4096 else f"pypto-real-{n}")


def flags(n):
    if n not in ORDER:
        raise ValueError(f"Unsupported token count {n}")
    q = min(n, 4096)

    def repeated(k):
        return ",".join([str(k)] * (n // q))

    return [
        "-p",
        "a5",
        "--ep",
        "8",
        "--dp",
        "8",
        "--cp",
        "1",
        "--lm-head-tp",
        "1",
        "--prefill-physical-experts-per-rank",
        "52",
        "--weight-bank-size",
        "40",
        "--capacity",
        str(n),
        "--query-lens",
        repeated(q),
        "--start-pos",
        repeated(131072 - q),
        "--max-seq-len",
        "131072",
        "--engram-storage",
        "device",
        "--engram-parallel-size",
        "4",
        "--engram-table-rows",
        "96014336",
        "--replay-lens",
        repeated(140),
        "--force-physical-routing",
    ]


def metadata(checkpoint, target):
    def shrink(data):
        hits = 0
        for key, value in data.items():
            if key == "engram_vocab_size":
                if value != 16000000:
                    raise ValueError("Unexpected Engram vocabulary")
                data[key] = value // 4
                hits += 1
            elif isinstance(value, dict):
                hits += shrink(value)
        return hits

    config = json.loads((checkpoint / "config.json").read_text())
    if shrink(config) != 1:
        raise ValueError("Expected exactly one Engram configuration")
    target.mkdir()
    for item in checkpoint.iterdir():
        if item.name != "config.json":
            (target / item.name).symlink_to(item)
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def provision(work, lib, revision, checkpoint):
    if git(lib, "rev-parse", "HEAD") != revision:
        raise ValueError("Source selection changed before provisioning")
    work.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(HERE / "real-di", work / "real-di", ignore=ignore)
    shutil.copy2(HERE / "common/checkpoint_io.py", work / "real-di")
    shutil.copy2(HERE / "common/prompt_bank.py", work / "real-di")
    metadata(checkpoint.resolve(strict=True), work / "real-di/checkpoint-engram-div4")
    for name in ("compare.py", "check_pairs.py", "summarize-deepinfer-megamoe.py"):
        shutil.copy2(HERE / name, work)
    for n in ORDER:
        case = case_dir(work, n)
        shutil.copytree(HERE / "common", case, ignore=ignore)
        history = "4k" if n == 4096 else str(min(n, 8192))
        shutil.copy2(HERE / "history" / f"{history}.py", case / "inject_kv.py")
        (case / "tokens").write_text(f"{n}\n")
        (case / "flags").write_text("\n".join(flags(n)) + "\n")
        (case / "tmp-dir").write_text(os.environ.get("PREFILL_SOCKET_ROOT", "/tmp") + "\n")
        dst = case / "src"
        dst.mkdir()
        with subprocess.Popen(
            ["git", "-C", lib, "archive", revision, "models", "golden"], stdout=subprocess.PIPE
        ) as archive:
            subprocess.run(["tar", "-x", "-C", dst], stdin=archive.stdout, check=True)
            if archive.wait():
                raise RuntimeError("Failed to export PyPTO-Lib")
        patch = HERE / "patches" / ("pypto-large.patch" if n > 8192 else "pypto.patch")
        data = patch.read_text()
        if n == 32768:
            # Raise the model, MHC Replay and MegaMoE limits together.
            if data.count("16384") != 3:
                raise ValueError("Unexpected capacity patch")
            data = data.replace("16384", "32768")
        subprocess.run(
            ["git", "apply", "--no-index", "-"],
            cwd=dst,
            input=data,
            text=True,
            env={**os.environ, "GIT_CEILING_DIRECTORIES": str(case)},
            check=True,
        )


def natural_case(work):
    """Give accuracy its own graph, prefix, mutable caches and output directory."""
    separate = work / "natural"
    case = case_dir(separate, 4096)
    case.mkdir(parents=True)
    template = case_dir(work, 4096)
    shutil.copytree(template / "src", case / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for src in (HERE / "common").iterdir():
        if src.is_file():
            shutil.copy2(src, case)
    for name in ("inject_kv.py", "tokens", "tmp-dir"):
        shutil.copy2(template / name, case)
    # The first 384 slots are the logical experts. The final 32 are replicas.
    # Keep the 52-slot ABI while sending only gate-selected IDs to MegaMoE.
    moe = case / "src/models/deepseek_v4_1_flash/prefill_moe.py"
    text = moe.read_text()
    limit = "(1024 if FORCE_PHYSICAL_ROUTING else _logical_limit)"
    if text.count(limit) != 1 or "dispatch_indices = indices" not in text:
        raise ValueError("Cannot identify natural prefill routing")
    moe.write_text(text.replace(limit, "(1024 if FORCE_PHYSICAL_ROUTING else _logical_limit + 32)"))
    options = flags(4096)
    options.remove("--force-physical-routing")
    (case / "flags").write_text("\n".join(options) + "\n")
    (case / "accuracy-only").touch()
    shutil.copy2(work / "resolved.sh", separate)
    dest = separate / "real-di"
    shutil.copytree(HERE / "real-di", dest, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(HERE / "common/prompt_bank.py", dest)
    if (work / "real-di/dataset.json").is_file():
        (dest / "dataset.json").symlink_to("../../real-di/dataset.json")
        (separate / "versions.json").symlink_to("../versions.json")
    for name in (
        "fixed-input.json",
        "checkpoint-engram-div4",
        "real-dense-dir",
        "real-moe-dir",
        "real-moe-ready",
        "real-moe-sizes.json",
        "real-shared.json",
    ):
        (dest / name).symlink_to(Path("../../real-di") / name)
    return separate
