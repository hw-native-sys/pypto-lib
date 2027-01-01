# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare isolated model copies and a reduced Engram metadata view for EP8 prefill."""

from hashlib import sha256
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


def _native_capacity(model):
    """Detect the coordinated upstream switch to per-case 32K support."""
    limits = [
        line for line in (model / "config.py").read_text().splitlines()
        if line.startswith("PREFILL_MAX_TOKENS = ")
    ]
    if limits == ["PREFILL_MAX_TOKENS = 8192"]:
        return False
    if limits != ["PREFILL_MAX_TOKENS = 32768"]:
        raise ValueError("Unknown prefill token limit")
    required = (
        ("hc.py", "#define MHC_REPLAY_ROWS {max(MOE_TOKENS, 8192)}"),
        ("kernels/mhc.cpp", "kMaxRows = MHC_REPLAY_ROWS;"),
        ("prefill_moe.py", "#define MOE_PREFILL_ROWS {MOE_TOKENS}"),
        ("kernels/megamoe.cpp", "kMaxTokensPerRank = MOE_PREFILL_ROWS;"),
        ("prefill_indexer.py", "logits_width = (pl.min(max_row_keys, MAX_REQUEST_KEYS)"),
        ("prefill_indexer.py", "row_keys = pl.min(max_row_keys, MAX_REQUEST_KEYS)"),
    )
    for name, marker in required:
        if (model / name).read_text().count(marker) != 1:
            raise ValueError(f"Unknown prefill capacity contract in {name}")
    return True


def _adapt_gate(text):
    """Keep either upstream gate path, then replace only the physical dispatch IDs."""
    gate = "n_experts=EP_SIZE * local_experts, topk=TOPK, capacity=MOE_TOKENS"
    if text.count(gate) != 2:
        raise ValueError("Unknown full or padded prefill gate")
    text = text.replace(gate, "n_experts=N_EXPERTS, topk=TOPK, capacity=MOE_TOKENS")
    # The fused path consumes logical gate weights, independently of replica count.
    text = text.replace("local_experts * EP_SIZE == GATE_SPLITK_EXPERTS", "N_EXPERTS == GATE_SPLITK_EXPERTS")
    for result, source in (("ready", "normalized"), ("moe_ready", "padded_input")):
        call = f"                {result} = prefill_megamoe(\n                    indices, {source}, weights,"
        if text.count(call) != 1:
            raise ValueError(f"Unknown prefill dispatch for {source}")
        select = """                if FORCE_PHYSICAL_ROUTING:
                    routes = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
                    dispatch_indices = force_prefill_physical_routes(routes, active, rank, local_experts)
                else:
                    dispatch_indices = indices
"""
        text = text.replace(call, select + call.replace("indices,", "dispatch_indices,"))
    return text


def _adapt_forward(text, n):
    """Select the checkpoint vocabulary and the exact measured graph in the private CLI."""
    changes = [("vocab_rows = max(1, CAPACITY) + 17", "vocab_rows = VOCAB")]
    if n > 8192:
        changes.extend(
            [
                (
                    "specs = build_tensor_specs(args, dspark=True, max_seq_len=max_seq_len)",
                    "specs = build_tensor_specs(args, dspark=False, max_seq_len=max_seq_len)",
                ),
                (
                    "fn=l3_prefill_fwd_dspark if args.runtime_dir else l3_prefill_fwd_dspark.specialize(),",
                    "fn=l3_prefill_fwd if args.runtime_dir else l3_prefill_fwd.specialize(),",
                ),
            ]
        )
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError(f"Unknown prefill entry point at {old}")
        text = text.replace(old, new)
    return text


# These are the two observed combinations of selector, bindings and native writer.
_WRITER_SOURCES = ("prefill_fwd.py", "prefill_c1a_reuse.py", "kernels/prefill_reuse_qkv.hpp")
_STAGED_WRITER_16K = {
    "33290e1179e344a7a83431523e66cf361d759435ceeffd2d3594e3d9c29fcd1e",  # a0044b21
    "3a4bc11a25bb227145e61e5ea11a502217e49dee3b7d73cee6c9054915b1ced2",  # 687bdc51
}


def _stage_writer_at_limit(model, tokens):
    """At the 16K boundary the affected CP1 local writer faults in prepare_slots."""
    if tokens != 16384 or not all((model / name).is_file() for name in _WRITER_SOURCES):
        return False
    hashes = (sha256((model / name).read_bytes()).digest() for name in _WRITER_SOURCES)
    if sha256(b"".join(hashes)).hexdigest() not in _STAGED_WRITER_16K:
        return False
    entry = model / "prefill_fwd.py"
    source = entry.read_text()
    selector = "STAGE_REUSE_SLOTS = CP_SIZE == 1 and CAPACITY > LOCAL_SLOT_ROWS"
    if source.count(selector) != 1:
        raise ValueError("Unexpected CP1 slot writer selector")
    entry.write_text(source.replace(selector, selector.replace(" > ", " >= ")))
    return True


def provision(work, lib, revision, checkpoint):
    """Prepare each independent case and report whether the 16K selector was adapted."""
    if git(lib, "rev-parse", "HEAD") != revision:
        raise ValueError("Source selection changed before provisioning")
    work.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(HERE / "real-di", work / "real-di", ignore=ignore)
    shutil.copy2(HERE / "common/checkpoint_io.py", work / "real-di")
    shutil.copy2(HERE / "common/prompt_bank.py", work / "real-di")
    metadata(checkpoint.resolve(strict=True), work / "real-di/checkpoint-engram-div4")
    for name in ("compare.py", "check_pairs.py", "summarize-deepinfer-megamoe.py", "host_evidence.py"):
        shutil.copy2(HERE / name, work)
    adapted = False
    for n in ORDER:
        case = case_dir(work, n)
        shutil.copytree(HERE / "common", case, ignore=ignore)
        shutil.copy2(HERE.parent / "v41_runtime.py", case)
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
        model = dst / "models/deepseek_v4_1_flash"
        if _stage_writer_at_limit(model, n):
            adapted = True
        data = (HERE / "patches/pypto.patch").read_text()
        if n > 8192 and not _native_capacity(model):
            # Only the original 8K model needs larger kernels and the per-request Indexer bound.
            extra = (HERE / "patches/pypto-large.patch").read_text()
            if extra.count("16384") != 3:
                raise ValueError("Unexpected capacity patch")
            data += extra.replace("16384", str(n))
        subprocess.run(
            ["git", "apply", "--no-index", "-"],
            cwd=dst,
            input=data,
            text=True,
            env={**os.environ, "GIT_CEILING_DIRECTORIES": str(case)},
            check=True,
        )
        moe = model / "prefill_moe.py"
        moe.write_text(_adapt_gate(moe.read_text()))
        entry = model / "prefill_fwd.py"
        entry.write_text(_adapt_forward(entry.read_text(), n))
    return adapted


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
    shutil.copy2(HERE.parent / "v41_runtime.py", case)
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
    (separate / "versions.json").symlink_to("../versions.json")
    for name in (
        "dataset.json",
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
