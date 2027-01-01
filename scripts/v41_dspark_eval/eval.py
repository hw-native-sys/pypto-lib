# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unified CLI for DeepSeek-V4.1-Flash 128K DSpark accuracy and performance evaluation on 8x Ascend A5.

Subcommands:
  doctor       Check toolchain provenance, disk assets, and run optional CPU self-tests (--self-test).
  sync         Select isolated checkouts for exact Git commits (no branch switching).
  init-config  Generate a clean, human-editable JSON configuration template.
  prepare      Offline CPU prep: prepack real weights + compile & L2-prebuild A5 artifacts.
  dump         Run pypto-serving to dump a real mid-inference 6-pool KV cache + reference trace.
  accuracy     Check standalone pypto-lib continuation (EP8, EPLB OFF, real weights).
  perf         Benchmark standalone pypto-lib 128K decode (default equivalent EP64, balanced routing, static EPLB).
  report       Generate a unified timestamped Markdown + JSON + CSV report from existing result artifacts.
  run          End-to-end orchestration (doctor -> prepare -> optional dump -> accuracy -> perf -> report).
"""

from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack, nullcontext
import csv
import hashlib
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shlex
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.v41_dspark_eval.terminal import add_display_args, launch

if __name__ == "__main__" and not os.environ.get("V41_EVAL_LOG_FILE") and not {"-h", "--help"}.intersection(sys.argv):
    raise SystemExit(launch(Path(__file__).resolve(), sys.argv[1:]))

import torch

from scripts.v41_dataset import dataset as prompt_bank
from scripts.v41_dspark_eval import dataset_kv, public_cache
from scripts.v41_dspark_eval.replay import ReplayGap, parse_device_gap, replay_gap
from scripts.v41_dspark_eval.token_check import TokenCheck, select_accuracy
from scripts.v41_dspark_eval.data_io import (
    BLOCK_SIZE,
    DECODE_SEQ,
    DSPARK_SPEC_TOKENS,
    LOG,
    STATE_ANCHOR,
    STATE_COMMITTED,
    STATE_DRAFT_COUNT,
    STATE_ENGRAM_HISTORY_START,
    STATE_ENGRAM_HISTORY_WIDTH,
    STATE_GENERATION,
    STATE_LIMIT,
    STATE_VALID,
    SUPPORTED_EP_MODES,
    DEFAULT_TARGET_ACCEPT_RATE,
    DEFAULT_PERF_EPS,
    DEFAULT_HBM_GIB_PER_CARD,
    DEFAULT_PER_RANK_BATCHES,
    PERF_CONTEXT_TOKENS,
    DEFAULT_ENGRAM_MODE,
    ENGRAM_MODES,
    ENGRAM_LAYER_ROWS,
    ENGRAM_TABLE_ROWS,
    ENGRAM_HASH_COLS,
    EngramHashTables,
    engram_layout,
    engram_hash_identity,
    engram_checkpoint_files,
    MIN_MTP_SLOTS,
    checkpoint_identity,
    WORLD_SIZE,
    EvalCaseConfig,
    backing_topology,
    bootstrap_python_paths,
    build_engram_hash_tables,
    build_eplb_placement,
    build_expanded_batch_plan,
    compute_engram_hashes_cpu,
    copy_cpu_to_stacked,
    default_model_dir,
    default_serving_dir,
    default_workdir,
    question_snapshot_dir,
    file_page_cache_pct,
    fmt_duration,
    fmt_gb,
    golden_eplb_map_routes,
    load_json,
    load_rank_shard_to_cpu,
    load_snapshot_metadata,
    make_accept_plan,
    parse_device_ids,
    prepack_routed_profile,
    prepack_shared_backbone,
    repo_root,
    save_json,
    save_tensor_lz4,
    warm_page_cache,
)
from scripts.v41_dspark_eval.runtime import (
    OPT_MARKER,
    STATE_FEEDBACK,
    PoolAllocationGeometry,
    StandaloneDSparkSession,
    a5_kernel_alignment,
    a5_text_only_assertions,
    worker_capacity_at_init,
    compile_case_subprocess,
    import_site_program,
    compile_single_in_process,
    extract_per_rank_device_ms,
    optimize_host_orch_file,
    optimize_host_orch_source,
    restore_host_orch_file,
    validate_artifact,
    check_snapshot_engram,
    snapshot_engram_mode,
    suite_build_identity,
    source_tree_identity,
)
from scripts.v41_dspark_eval.serving_dump import (
    DEFAULT_SAMPLE_QUESTION, prompts_file_digest, run_serving_dump, run_serving_precompile, snapshot_ready,
)
from scripts.v41_dspark_eval.versions import (
    DEFAULT_MODE, DEFAULT_PINS, LEGACY_ALIGNMENT_PAIRS, TEXT_ONLY_PAIRS, WORKER_CAPACITY_PAIRS,
    active_versions, add_version_args, configure_versions, resolve_pins, sources_dir, version_mode,
)
from scripts.v41_dspark_eval.weight_cache import cache_path, logical_path, prepare_cached_weights, public_weights, read_weights

REPORT_SCHEMA_VERSION = "v41_dspark_eval_report/v2"
DEFAULT_PERF_EPLB = True
EP8_SOURCE_REQUESTS = 8


# ---------------------------------------------------------------------------
# Environment Provenance & Configuration Helpers
# ---------------------------------------------------------------------------

def _git_info(path: Path | None, *, separate_runtime: bool = False) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"present": False, "path": str(path) if path else None}
    root = path.resolve()
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        changes = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            text=True, stderr=subprocess.DEVNULL,
        ).splitlines()
        # A verified runtime override changes only the unstaged submodule
        # pointer. Preserve staged edits and all unrelated changes.
        dirty = any(line != " M runtime" or not separate_runtime for line in changes)
        return {"present": True, "path": str(root), "branch": branch, "commit": sha, "dirty": dirty}
    except Exception:
        return {"present": True, "path": str(root), "branch": "unknown", "commit": "non-git", "dirty": None}


def collect_environment_provenance(
    *,
    model_dir: Path | None = None,
    workdir: Path | None = None,
    serving_dir: Path | None = None,
) -> dict[str, Any]:
    """Probe exact git SHAs and runtime versions for pypto-lib, pypto, simpler, pypto-serving, CANN, and PyTorch."""
    wd = (workdir or default_workdir()).resolve()
    mdir = (model_dir or default_model_dir()).resolve()
    sdir = serving_dir.resolve() if serving_dir is not None else default_serving_dir(wd)
    bootstrap_python_paths(serving_dir=sdir)

    pins = active_versions()

    def location(key: str, env: str) -> Path | None:
        value = pins.get(key, {}).get("path") or os.environ.get(env)
        return Path(value) if value else None

    pypto_root = location("pypto", "PYPTO_SRC")
    simpler_root = location("simpler", "SIMPLER_ROOT")
    simpler_info = _git_info(simpler_root)
    simpler_pin = pins.get("simpler", {})
    separate_runtime = bool(
        pins.get("pypto", {}).get("runtime_gitlink")
        and pypto_root and simpler_root and simpler_root.resolve() == (pypto_root / "runtime").resolve()
        and simpler_info.get("dirty") is False
        and simpler_info.get("commit") == simpler_pin.get("actual") == simpler_pin.get("requested")
    )

    cann_home = (
        os.environ.get("ASCEND_HOME_PATH")
        or os.environ.get("ASCEND_TOOLKIT_HOME")
        or os.environ.get("ASCEND_OPP_PATH")
        or "unset"
    )
    ptoas_root = os.environ.get("PTOAS_ROOT", "unset")

    now_local = datetime.now().astimezone()
    return {
        "captured_at_local": now_local.isoformat(timespec="seconds"),
        "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cann_home": cann_home,
        "ptoas_root": ptoas_root,
        "model_dir": str(mdir),
        "model_dir_exists": mdir.is_dir(),
        "workdir": str(wd),
        "version_mode": os.getenv("V41_EVAL_VERSION_MODE", DEFAULT_MODE),
        "pins": pins,
        "terminal_log": os.environ.get("V41_EVAL_LOG_FILE"),
        "repos": {
            "suite": _git_info(_REPO_ROOT),
            "pypto_lib": _git_info(repo_root()),
            "pto_isa": _git_info(location("pto_isa", "PTO_ISA_ROOT")),
            "pypto": _git_info(pypto_root, separate_runtime=separate_runtime),
            "simpler": simpler_info,
            "pypto_serving": _git_info(sdir),
        },
    }


def default_config_template(
    *,
    model_dir: Path | None = None,
    workdir: Path | None = None,
    serving_dir: Path | None = None,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    wd = (workdir or default_workdir()).resolve()
    mdir = (model_dir or default_model_dir()).resolve()
    sdir = serving_dir.resolve() if serving_dir is not None else default_serving_dir(wd)
    return {
        "lang": LOG.lang,
        "verbosity": "verbose" if LOG.verbose else "compact",
        "version_mode": DEFAULT_MODE,
        "pins": dict(DEFAULT_PINS),
        "show_sample": None,
        "paths": {
            "log_dir": "",
            "weight_cache_dir": "",
            "lib_dir": "",
            "pypto_src": os.environ.get("PYPTO_SRC", ""),
            "simpler_root": os.environ.get("SIMPLER_ROOT", ""),
            "ptoas_root": os.environ.get("PTOAS_ROOT", ""),
            "model_dir": str(mdir),
            "workdir": str(wd),
            "serving_dir": str(sdir) if sdir is not None else "",
            "snapshot_dir": str(wd / "snapshots" / "full_128k_r1"),
            "ep8_snapshot_dir": str(wd / "snapshots" / "full_128k_r8"),
        },
        "hardware": {
            "devices": "0,1,2,3,4,5,6,7",
            "hbm_gib_per_card": DEFAULT_HBM_GIB_PER_CARD,
        },
        "dump": {
            "dataset_dir": str((dataset_dir or prompt_bank.default_directory()).resolve()),
            "sample_question": None,
            "question_only": False,
            "prompts_file": None,
            "prompt_tokens": PERF_CONTEXT_TOKENS,
            "prefill_chunk_tokens": 2048,
            "requests_per_rank": 1,
            "warmup_steps": 2,
            "verify_steps": 16,
            "lm_head_tp": 8,
            "engram_mode": DEFAULT_ENGRAM_MODE,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 2026,
            "resumable": True,
            "max_wall_sec": 140.0,
        },
        "accuracy": {
            "ep_mode": 8,
            "eplb": False,
            "routing_mode": "real",
            "lm_head_tp": 8,
            "engram_mode": DEFAULT_ENGRAM_MODE,
            "max_steps": 16,
            "mode": "strict",
            "conf_atol": 1e-4,
        },
        "perf": {
            "ep_mode": list(DEFAULT_PERF_EPS),
            "eplb": {"8": DEFAULT_PERF_EPLB, "64": DEFAULT_PERF_EPLB},
            "routing_mode": {"8": "real", "64": "balanced"},
            "ep8_prompts_file": None,
            "per_rank_batches": list(DEFAULT_PER_RANK_BATCHES),
            "device_gap": "off",
            "accept_control": True,
            "target_accept_rate": DEFAULT_TARGET_ACCEPT_RATE,
            "lm_head_tp": 1,
            "engram_mode": DEFAULT_ENGRAM_MODE,
            "weight_bank_size": 40,
            "draft_weight_bank_size": 3,
            "eplb_max_replicas": 8,
            "warmup": 3,
            "rounds": 10,
            "optimize_host_orch": True,
            "packed_routed_weights": True,
            "enable_chip_swimlane": 0,
        },
    }


def _load_optional_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    return load_json(Path(path).resolve())


def _parse_batches(raw: str | list[int]) -> list[int]:
    if isinstance(raw, list):
        if any(type(x) is not int for x in raw):
            raise ValueError("Expected integer request counts in perf.per_rank_batches")
        return list(raw)
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def _resolve_artifact_dir(
    artifacts_root: Path,
    cfg: EvalCaseConfig,
    *,
    explicit_dir: Path | None = None,
) -> Path:
    directory = (explicit_dir or artifacts_root / cfg.artifact_case_key).resolve()
    try:
        validate_artifact(directory, cfg)
    except ValueError as exc:
        raise ValueError(f"{exc}. Rerun prepare with the requested case options.") from exc
    return directory


def _option(args: argparse.Namespace, config: dict[str, Any], name: str, default: Any) -> Any:
    value = getattr(args, name, None)
    return config.get(name, default) if value is None else value


def _check_perf_acceptance(control: bool, target: float) -> None:
    """Reject a stale performance configuration before preparing or allocating devices."""
    if control is not True or target != DEFAULT_TARGET_ACCEPT_RATE:
        raise ValueError(LOG.text(
            f"性能测试要求 perf.accept_control=true、perf.target_accept_rate={DEFAULT_TARGET_ACCEPT_RATE}。"
            "请更新配置或重新运行 init-config。",
            f"Performance requires perf.accept_control=true and perf.target_accept_rate={DEFAULT_TARGET_ACCEPT_RATE}. "
            "Update the configuration or rerun init-config.",
        ))


def _check_single_dispatch(swimlane: int) -> None:
    if swimlane != 0:
        raise ValueError(LOG.text(
            "性能测试要求 enable_chip_swimlane=0。双遍采集会在同一批 KV 上连续解码两次。",
            "Set enable_chip_swimlane=0 for performance. Two-pass capture advances the same KV twice.",
        ))


def _perf_modes(value: Any) -> tuple[int, ...]:
    if value == "all":
        return SUPPORTED_EP_MODES
    if isinstance(value, str):
        value = [int(v.strip()) for v in value.split(",")]
    modes = tuple(value) if isinstance(value, (list, tuple)) else (value,)
    if (not modes or any(type(ep) is not int or ep not in SUPPORTED_EP_MODES for ep in modes)
            or len(set(modes)) != len(modes)):
        raise ValueError("Expected distinct EP modes from 8, 16, 32 and 64, or all")
    return modes


def _perf_cases(args: argparse.Namespace, perf: dict[str, Any]) -> list[EvalCaseConfig]:
    """Resolve the same physical cases for preparation and execution."""
    modes = _perf_modes(_option(args, perf, "ep_mode", DEFAULT_PERF_EPS))
    if args.batches is None and "global_batches" in perf:
        raise ValueError(LOG.text(
            "旧配置 perf.global_batches 使用全局批量。请改用 perf.per_rank_batches（每卡请求数）或重新运行 init-config。",
            "Replace legacy perf.global_batches with perf.per_rank_batches (requests per card) or rerun init-config.",
        ))
    batches = _parse_batches(args.batches if args.batches is not None else perf.get("per_rank_batches", list(DEFAULT_PER_RANK_BATCHES)))
    if not batches or len(set(batches)) != len(batches):
        raise ValueError("Expected a nonempty list of distinct per-card batch sizes")
    options = {
        name: _option(args, perf, name, default)
        for name, default in (
            ("accept_control", True), ("lm_head_tp", 1),
            ("weight_bank_size", 40), ("draft_weight_bank_size", 3), ("engram_mode", DEFAULT_ENGRAM_MODE),
            ("packed_routed_weights", True), ("enable_chip_swimlane", 0), ("eplb_max_replicas", 8),
        )
    }
    if not all(isinstance(options[k], bool) for k in ("accept_control", "packed_routed_weights")):
        raise ValueError("Expected boolean values for accept_control and packed_routed_weights")
    _check_perf_acceptance(options["accept_control"], _option(args, perf, "target_accept_rate", DEFAULT_TARGET_ACCEPT_RATE))
    if options["enable_chip_swimlane"] not in range(5):
        raise ValueError("enable_chip_swimlane must be in [0, 4]")
    if args.command != "prepare":
        _check_single_dispatch(options["enable_chip_swimlane"])

    def per_ep(name, mode, default):
        value = _option(args, perf, name, default)
        if isinstance(value, dict):
            if any(key not in {str(ep) for ep in SUPPORTED_EP_MODES} for key in value):
                raise ValueError(f"Invalid EP key in perf.{name}")
            return value.get(str(mode), default)
        return value  # Explicit CLI flags and legacy scalar settings cover all selected modes.

    cases = []
    for mode in modes:
        eplb = per_ep("eplb", mode, DEFAULT_PERF_EPLB)
        routing = per_ep("routing_mode", mode, "balanced" if mode == 64 else "real")
        if not isinstance(eplb, bool):
            raise ValueError("Expected a boolean EPLB setting for each EP mode")
        for batch in batches:
            cases.append(EvalCaseConfig(
                ep_mode=mode, eplb=eplb, routing_mode=routing, global_batch=batch * WORLD_SIZE, **options,
            ))
    return cases


def _accept_schedule(warmup: int, rounds: int, per_rank_batch: int, target_rate: float) -> torch.Tensor:
    """Keep rounding and the phase of the measured schedule independent of warmup."""
    measured = make_accept_plan(rounds, WORLD_SIZE, per_rank_batch, target_rate)
    if not warmup:
        return measured
    return torch.cat([make_accept_plan(warmup, WORLD_SIZE, per_rank_batch, target_rate), measured])


# ---------------------------------------------------------------------------
# Accuracy Verification (EP8, EPLB OFF, Real Weights + Dumped KV Cache)
# ---------------------------------------------------------------------------

def _tensor_exact(actual: torch.Tensor, ref: torch.Tensor) -> bool:
    return actual.shape == ref.shape and actual.dtype == ref.dtype and torch.equal(
        actual.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8),
    )


def _float_metrics(actual: torch.Tensor, ref: torch.Tensor) -> dict[str, float | bool]:
    if actual.shape != ref.shape or actual.dtype != ref.dtype or not actual.numel():
        raise ValueError("Accuracy verification requires nonempty tensors with matching shapes and dtypes")
    a = actual.to(torch.float64).reshape(-1)
    r = ref.to(torch.float64).reshape(-1)
    if not torch.isfinite(a).all() or not torch.isfinite(r).all():
        raise ValueError("Nonfinite confidence or hidden state during accuracy verification")
    diff = (a - r).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = float((a.norm() * r.norm()).item())
    cos = float(torch.dot(a, r).item() / denom) if denom > 0 else (1.0 if max_abs == 0.0 else 0.0)
    return {
        "exact": _tensor_exact(actual, ref),
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "cosine_sim": min(1.0, cos) if max_abs == 0.0 else cos,
    }


def _readable_continuation(text: str, *, complete_answer: bool = False) -> bool:
    """Use a lightweight text heuristic to skip short, repetitive and punctuation-heavy fragments."""
    import re

    if complete_answer and len(text) <= 600 and not re.search(r"(.{1,20})\1{3}", text):
        return any(c.isalnum() for c in text)
    if not 10 <= len(text) <= 600 or len(set(text)) < 6:
        return False
    if sum(c.isalpha() for c in text) < 0.65 * len(text) or re.search(r"(.{1,20})\1{3}", text):
        return False
    if len(re.findall(r"[\u3400-\u9fff]", text)) >= 8 and re.search(r"[\u3400-\u9fff]{4}", text):
        return True
    words = re.findall(r"[a-z]+", text.lower())
    connectors = {
        "a", "an", "and", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "the", "to", "with",
    }
    return len(set(words)) >= 5 and bool(connectors.intersection(words)) and sum(len(w) >= 3 for w in words) >= 3


class _VerifiedAnswer:
    """Decode only the first request's accepted prefix, outside the device timers."""

    def __init__(self, model_dir: Path, context: dict, mode: str, anchor: int | None) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.context = context
        self.mode = mode
        self.anchor = anchor
        self.warmup = context.get("warmup_token_ids", [])
        self.prefix = ([anchor] if anchor is not None else []) + self.warmup
        self.ids: list[int] = []
        eos = load_json(model_dir / "config.json").get("eos_token_id")
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.special = set(self.tokenizer.get_added_tokens_decoder())
        self.vocab = self.tokenizer.get_vocab_size()
        self.stop = ""
        self.text = ""
        self.emitted = ""
        self.complete_ids = 0

    def append(self, accepted: list[int], step: int, *, final: bool = False) -> None:
        """Stop at the first EOS, including one in the middle of a DSpark block."""
        from scripts.v41_dspark_eval.serving_dump import sample_line

        if self.stop:
            return
        for token in accepted:
            if token in self.eos:
                self.stop = "eos"
                break
            if not 0 <= token < self.vocab or token in self.special:
                self.stop = "special"
                break
            if len(self.ids) >= 256:
                self.stop = "limit"
                break
            self.ids.append(token)
        if any(i in self.eos or i in self.special or not 0 <= i < self.vocab for i in self.prefix):
            self.stop = "special"
            return

        # Byte-fallback tokens may span steps. Decode the bounded prefix together
        # and wait for the next step if the current UTF-8 character is incomplete.
        raw = self.tokenizer.decode(self.prefix + self.ids, skip_special_tokens=False)
        if raw.endswith("\ufffd"):
            return
        text = sample_line(raw)
        if len(text) > 600:
            self.stop = "limit"
            return
        if not text or not text.startswith(self.text):
            if raw.strip():
                self.stop = "unsafe"
            return
        self.text, self.complete_ids = text, len(self.ids)
        if not LOG.verbose or text == self.emitted:
            return
        if not (self.stop or final or len(text) - len(self.emitted) >= 8 or step % 3 == 0):
            return
        fragment = text[len(self.emitted):]
        LOG.detail("OUTPUT", LOG.text(f"第 {step} 步 · 新增文本  ", f"Step {step} · New text  ") + fragment)
        self.emitted = text

    def result(self) -> dict[str, Any] | None:
        if self.stop == "unsafe" or not self.text:
            return None
        complete = self.stop == "eos" and self.context["prompt_kind"] == "question"
        if not _readable_continuation(self.text, complete_answer=complete):
            return None
        return {
            "source": "accuracy_accepted_ids", "rank": 0, "request": 0, "engram_mode": self.mode,
            "prompt": self.context["prompt"], "prompt_kind": self.context["prompt_kind"],
            "prompt_is_excerpt": self.context["prompt_is_excerpt"], "custom": self.context["custom"],
            "text": self.text, "token_ids": self.ids[:self.complete_ids], "continuation": True,
            "prefill_token_id": self.anchor, "warmup_token_ids": self.warmup,
            "stop_reason": self.stop or "step_limit",
        }


def _check_accuracy_options(accuracy: dict) -> None:
    if accuracy.get("routing_mode", "real") != "real":
        raise ValueError("Accuracy requires real routing")
    if accuracy.get("ep_mode", WORLD_SIZE) != WORLD_SIZE or accuracy.get("eplb", False) is not False:
        raise ValueError(LOG.text("精度验证要求原生 EP8 且关闭 EPLB。", "Accuracy requires native EP8 with EPLB off."))


def _dump_options(args: argparse.Namespace, config: dict) -> dict:
    dump = dict(config.get("dump", {}))
    for field in ("prompts_file", "sample_question", "question_only"):
        value = getattr(args, field, None)
        if value is not None:
            dump[field] = value
    if getattr(args, "command", None) == "dump" and not dump.get("sample_question"):
        dump["sample_question"] = os.environ.get("V41_EVAL_QUESTION")
    selected = getattr(args, "dataset_dir", None)
    if dump.get("sample_question") is not None or dump.get("question_only") or dump.get("prompts_file"):
        if selected:
            raise ValueError("--dataset-dir cannot be combined with other prompt options")
        dump.pop("dataset_dir", None)
    else:
        dump["dataset_dir"] = str(selected or dump.get("dataset_dir") or prompt_bank.default_directory())
        dump.setdefault("requests_per_rank", 1)
    return dump


def _ep8_snapshot(args, config: dict, workdir: Path) -> Path:
    path = getattr(args, "ep8_snapshot_dir", None) or config.get("paths", {}).get("ep8_snapshot_dir")
    return Path(path or workdir / "snapshots" / "full_128k_r8").resolve()


def _ep8_dump_options(args, config: dict) -> dict:
    """Use eight different requests per rank with separate KV pages."""
    path = getattr(args, "ep8_prompts_file", None) or config.get("perf", {}).get("ep8_prompts_file")
    dump = dict(config.get("dump", {}), requests_per_rank=EP8_SOURCE_REQUESTS,
                prompts_file=None, sample_question=None, question_only=False,
                prompt_tokens=PERF_CONTEXT_TOKENS, prefill_chunk_tokens=4096, verify_steps=1)
    if not path:
        dump["dataset_dir"] = str(getattr(args, "dataset_dir", None) or dump.get("dataset_dir")
                                  or prompt_bank.default_directory())
        return dump
    if getattr(args, "dataset_dir", None):
        raise ValueError("--dataset-dir cannot be combined with --ep8-prompts-file")
    path = Path(path).resolve()
    count = WORLD_SIZE * EP8_SOURCE_REQUESTS
    questions = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(questions) != count or len(set(questions)) != count:
        raise ValueError(LOG.text(
            f"原生 EP8 性能测试需要 {count} 条不同的问题，每卡 {EP8_SOURCE_REQUESTS} 条。",
            f"Native EP8 performance requires {count} distinct questions ({EP8_SOURCE_REQUESTS} per rank).",
        ))
    dump.pop("dataset_dir", None)
    dump["prompts_file"] = path
    return dump


def _check_request_config(
    dump: dict, manifest: dict | None, *, performance: bool,
) -> None:
    """Bind a request file or question to its prepared KV before starting a session."""
    geometry = manifest["pool_geometry"] if manifest else {}
    recorded = manifest.get("dump_config", {}) if manifest else {}
    directory = dump.get("dataset_dir")
    if performance and "decode_anchor" in recorded:
        raise ValueError("The pre-answer capture is reserved for EP8 accuracy")
    if directory and (dump.get("sample_question") or dump.get("question_only") or dump.get("prompts_file")):
        raise ValueError("Cannot mix dataset and custom prompts")
    direct = dump.get("question_only", False)
    if direct and (performance or not dump.get("sample_question")):
        raise ValueError(LOG.text("纯问答需要 --sample-question，使用 run 时请指定 --skip-perf。",
                                  "Question-only mode requires --sample-question and, for run, --skip-perf."))
    if manifest and dump.get("sample_question") and direct != recorded.get("question_only", False):
        raise ValueError("Question template differs from the snapshot. Select a new snapshot directory.")
    tokens = None if direct else dump.get("prompt_tokens", PERF_CONTEXT_TOKENS if performance else None)
    if performance and tokens != PERF_CONTEXT_TOKENS:
        raise ValueError("Performance requires 128K (131072) prompt tokens per request")
    for field, expected in (("prompt_tokens", tokens), ("requests_per_rank", dump.get("requests_per_rank"))):
        if not manifest:
            continue
        actual = geometry.get(field)
        if (expected is not None and actual != expected) or recorded.get(field, actual) != actual:
            raise ValueError(LOG.text(
                f"快照的 {field} 与请求不符，请选择匹配的快照或重新采集。",
                f"Snapshot {field} mismatch. Select a matching snapshot or capture a fresh one.",
            ))
    path = dump.get("prompts_file")
    question = dump.get("sample_question")
    if path and question is not None:
        raise ValueError("--prompts-file and --sample-question cannot be combined")
    width = geometry.get("requests_per_rank", dump.get("requests_per_rank", 1))
    if not directory and not path and not question:
        directory = prompt_bank.default_directory()
    if directory:
        if not manifest:
            return
        if not recorded.get("dataset_id") or recorded.get("prompts_file_sha256") or recorded.get("sample_question_sha256"):
            raise ValueError("Expected a natural dataset capture. Select a fresh snapshot directory")
        expected_data = dataset_kv.binding(
            dataset_kv.dataset(directory, geometry["prompt_tokens"], requests_per_rank=width)
        )
        if recorded.get("question_only") or any(recorded.get(k) != v for k, v in expected_data.items()):
            raise ValueError("Selected dataset and snapshot disagree")
        return
    if recorded.get("dataset_id"):
        raise ValueError("Custom questions need a separate capture")
    if manifest and not direct and recorded.get("background_dataset_id") != prompt_bank.default_directory().name:
        raise ValueError("Recapture custom long questions with the natural book backgrounds")
    count = int(width) * WORLD_SIZE
    if path:
        digest = prompts_file_digest(Path(path), count)
        if manifest and digest != recorded.get("prompts_file_sha256"):
            raise ValueError(LOG.text("快照与请求文件不匹配，请为新请求重新采集快照。",
                                      "Request file differs from snapshot. Capture fresh KV for these requests."))
    if question and manifest and hashlib.sha256(question.encode()).hexdigest() != recorded.get("sample_question_sha256"):
        raise ValueError(LOG.text("快照与问题不匹配，请为新问题重新采集快照。",
                                  "Question differs from snapshot. Capture fresh KV for this question."))


def _check_answer_anchor(manifest, state, slots, live, directory):
    """Validate all eight ungenerated answers at the exact prompt boundary."""
    cfg = manifest["dump_config"]
    geom = manifest["pool_geometry"]
    if (cfg["decode_anchor"] != "last_prompt_token" or cfg["prefill_tokens"] != 131071
            or geom["prompt_tokens"] != 131072 or geom["requests_per_rank"] != 1
            or geom["dump_seq_lens"] != [131072] * WORLD_SIZE
            or cfg["warmup_steps"] != 0 or manifest["warmup_steps"] != 0
            or not bool((live[:, 0, STATE_DRAFT_COUNT] == 0).all())):
        raise ValueError("Expected a fresh prompt without generated tokens or proposals")
    bank = dataset_kv.dataset(directory or prompt_bank.default_directory(), 131072)
    held = state["state_tokens"][torch.arange(WORLD_SIZE), slots[:, 0], 0]
    history = live[:, 0, STATE_ENGRAM_HISTORY_START:STATE_ENGRAM_HISTORY_START + STATE_ENGRAM_HISTORY_WIDTH]
    for rank, prompt in enumerate(bank["prompts"]):
        if (held[rank].item() != prompt[-1]
                or history[rank].tolist() != prompt[-2:-2 - STATE_ENGRAM_HISTORY_WIDTH:-1]):
            raise ValueError(f"Rank {rank} is not at the last prompt token")


def _check_decode_positions(manifest: dict, state: dict, host: dict, dataset_dir=None) -> None:
    """Confirm that live slot positions agree with the recorded prompt and serving warmup."""
    geom = manifest["pool_geometry"]
    width = int(geom["requests_per_rank"])
    slots = host["slot_ids"][:, :width].long()
    meta = state["state_meta"]
    if (width < 1 or slots.shape != (WORLD_SIZE, width) or meta.shape[0] != WORLD_SIZE
            or bool(((slots < 0) | (slots >= meta.shape[1])).any())
            or bool((host["slot_ids"][:, width:] >= 0).any())):
        raise ValueError("Unexpected active requests in the KV snapshot")
    # The serving dump reserves every block in each live request's tables.
    # Reject invalid source pages instead of populating a replica with zeros.
    for name, capacity in (
        ("target_window_table", "window_pages_per_source"),
        ("target_c2a_table", "c2a_pages_per_source"),
        ("target_c1a_table", "c1a_pages_per_source"),
        ("state_block_table", "state_slots_per_source"),
        ("draft_table", "draft_blocks_per_layer"),
    ):
        pages = host[name][..., :width, :]
        if bool(((pages < 0) | (pages >= geom[capacity])).any()):
            raise ValueError(f"Invalid source page in {name}")
    for kind in ("c2a", "c1a"):
        if not torch.equal(host[f"{kind}_index_block_table"][:, :width], host[f"target_{kind}_table"][:, :width]):
            raise ValueError(f"Inconsistent {kind} KV and index blocks")
    if any(row.unique().numel() != width for row in slots):
        raise ValueError("Duplicate active slots in the KV snapshot")
    live = meta[torch.arange(WORLD_SIZE)[:, None], slots]
    if not torch.equal(live[:, :, STATE_GENERATION], host["generations"][:, :width]):
        raise ValueError("Snapshot slot generations differ from serving inputs")
    anchors = live[:, :, STATE_ANCHOR]
    answers = "decode_anchor" in manifest.get("dump_config", {})
    if answers:
        _check_answer_anchor(manifest, state, slots, live, dataset_dir)
    if (not bool((live[:, :, STATE_VALID] == 1).all()) or not torch.equal(anchors, live[:, :, STATE_COMMITTED])
            or bool((anchors < geom["prompt_tokens"] - int(answers)).any())
            or (anchors + 1).flatten().tolist() != geom["dump_seq_lens"]):
        raise ValueError("Snapshot decode positions do not match the prepared KV and sequence lengths")


def _compatible_snapshot(
    directory: Path | None, manifest: dict, model_dir: Path, *, performance: bool = True, dataset_dir=None,
) -> bool:
    config = manifest.get("dump_config", {})
    source = config.get("model_source_identity")
    consumer = source_tree_identity(repo_root() / "models/deepseek_v4_1_flash")
    same_source = bool(source and source == consumer)
    if directory is None or not directory.is_relative_to(public_cache.ROOT):
        return same_source
    if not config.get("dataset_id") or not (same_source or (performance and public_cache.verified_consumer(consumer))):
        return False
    dataset_kv.verified_snapshot(
        dataset_dir or prompt_bank.default_directory(), checkpoint_identity(model_dir),
        manifest["pool_geometry"]["prompt_tokens"], path=directory, manifest=manifest,
        answers="decode_anchor" in config,
    )
    return True


def _snapshot_input(args, config: dict, wd: Path, model_dir: Path, *, perf_only: bool) -> Path:
    """Share reviewed inputs for performance and comparisons to a fixed reference token stream."""
    dump = _dump_options(args, config)
    length = dump.get("prompt_tokens", PERF_CONTEXT_TOKENS)
    width = dump.get("requests_per_rank", 1)
    default = wd / "snapshots" / f"full_{length // 1024}k_r{width}"
    explicit = getattr(args, "snapshot_dir", None)
    configured = config.get("paths", {}).get("snapshot_dir")
    if configured and Path(configured).resolve() == wd / "snapshots" / "full_128k_r1":
        configured = None
    local = Path(explicit or configured or default).resolve()
    if (explicit or local != default or local.exists() or not dump.get("dataset_dir")
            or not model_dir.is_dir() or width != 1):
        return local
    shared = dataset_kv.path_for(prompt_bank.default_directory().name, checkpoint_identity(model_dir), length)
    if snapshot_ready(shared, require_trace=not perf_only):
        manifest = load_json(shared / "manifest.json")
        token = (getattr(args, "accuracy_mode", None) or config.get("accuracy", {}).get("mode")) == "token"
        if _compatible_snapshot(shared, manifest, model_dir, performance=perf_only or token, dataset_dir=dump["dataset_dir"]):
            LOG.info("KVCACHE", LOG.text("复用公共快照  ", "Using site snapshot  ") + str(shared))
            return shared
    return local


def _snapshot_tables(
    model_dir: Path, manifest: dict, host_meta: dict, mode: str, *, directory: Path, performance: bool, dataset_dir=None,
) -> tuple[EngramHashTables, str]:
    """Validate the lookup contract before any device is initialized."""
    snapshot_engram_mode(manifest)
    if not _compatible_snapshot(directory, manifest, model_dir, performance=performance, dataset_dir=dataset_dir):
        raise ValueError(LOG.text("快照缺少模型源码指纹或指纹不匹配，请用新目录重新采集。",
                                  "Missing or mismatched model source identity. Capture fresh KV in a new directory."))
    expected = manifest.get("dump_config", {}).get("checkpoint_identity")
    if expected and expected != checkpoint_identity(model_dir):
        raise ValueError("Selected model differs from the snapshot checkpoint")
    tables = build_engram_hash_tables(model_dir, mode=mode)
    digest = check_snapshot_engram(manifest, host_meta, tables)
    LOG.detail("ENGRAM", LOG.text(
        "完整表校验通过，两个 Engram 层的 48 个哈希列与快照一致",
        "Full tables verified. All 48 hash columns match the snapshot",
    ) + f"  ·  {digest[:12]}")
    return tables, digest


def _check_existing_snapshot(
    directory: Path, model_dir: Path, dump: dict, *, performance: bool, accuracy: bool = False,
    token_reference: bool = False,
) -> None:
    """Reject incompatible snapshots before compiling a sweep or accepting a cached result."""
    if not (directory / "manifest.json").is_file():
        _check_request_config(dump, None, performance=performance)
        return
    manifest = load_json(directory / "manifest.json")
    mode = snapshot_engram_mode(manifest)
    _check_request_config(dump, manifest, performance=performance)
    if (directory / "host_meta.pt").is_file() and (directory / "dspark_state.pt").is_file():
        _, state, host = load_snapshot_metadata(directory)
        _check_decode_positions(manifest, state, host, dump.get("dataset_dir"))
        _snapshot_tables(model_dir, manifest, host, mode, directory=directory,
                         performance=token_reference or (performance and not accuracy), dataset_dir=dump.get("dataset_dir"))


_STEP_INPUTS = (
    "slot_ids", "generations", "target_window_table", "target_c2a_table", "target_c1a_table",
    "c2a_index_block_table", "c1a_index_block_table", "state_block_table", "draft_table",
    "sampling_temperatures", "sampling_top_ps", "sampling_seeds", "attention_num_tokens", "moe_num_tokens",
)
_STEP_OUTPUTS = ("active_widths", "accepted_counts", "accepted_ids", "last_sampled", "draft_ids",
                 "committed", "confidences")


def _set_accuracy_inputs(buffers, inputs):
    for key in _STEP_INPUTS:
        buffers[key].copy_(inputs[key].to(buffers[key].dtype))


def _static_accuracy_inputs(steps):
    """Require an immutable input set and the native positive-count SPMD launch."""
    first = steps[0]["inputs"]
    for name in ("attention_num_tokens", "moe_num_tokens"):
        counts = first[name]
        if counts.shape != (WORLD_SIZE,) or counts[0] <= 0 or not torch.equal(counts, counts[:1].expand_as(counts)):
            return False
    return all(torch.equal(row["inputs"][key], first[key]) for row in steps[1:] for key in _STEP_INPUTS)


def _check_final_feedback(state, live):
    if not all(_tensor_exact(state[key], live[key]) for key in STATE_FEEDBACK):
        raise RuntimeError("Accuracy feedback differs from final resident state")


def _replay_accuracy(session, steps, width):
    """Retire snapshots in order. Do not inspect mutable resident state during replay."""
    from scripts.v41_dspark_eval.replay import replay_steps

    _set_accuracy_inputs(session.host_buffers, steps[0]["inputs"])
    history = []

    def submit(index, slot):
        return session.submit_step(slot, capture_first=index == 0)

    def consume(index, slot, interval):
        # Slots are reused two steps later. Preserve only the active requests.
        buffers = session.host_slots[slot]
        outputs = {key: buffers[key][:, :width].clone() for key in _STEP_OUTPUTS}
        state = {}
        for name, key in STATE_FEEDBACK.items():
            value = buffers[key]
            if name.startswith("mtp_"):
                value = value.unflatten(1, (-1, DSPARK_SPEC_TOKENS))
            state[name] = value[:, :width].clone()
        history.append((outputs, state, interval))

    replay_steps(len(steps), submit, consume)
    return history


def run_accuracy_eval(
    *,
    snapshot_dir: Path,
    request_config: dict | None = None,
    device: str = "0,1,2,3,4,5,6,7",
    model_dir: Path | None = None,
    workdir: Path | None = None,
    prepacked_dir: Path | None = None,
    artifacts_root: Path | None = None,
    artifact_dir: Path | None = None,
    output_dir: Path | None = None,
    lm_head_tp: int | None = None,
    engram_mode: str | None = None,
    packed_routed_weights: bool = True,
    max_steps: int | None = None,
    conf_atol: float = 1e-4,
    accuracy_mode: str = "strict",
    host_trace: bool = False,
    emit_report: bool = True,
    command_line: str | None = None,
) -> dict[str, Any]:
    """Compare standalone DSpark outputs and recorded state against a pypto-serving trace."""
    from scripts.v41_dspark_eval.serving_dump import (
        active_decode_state, load_reference_trace, sample_enabled, sample_line,
    )

    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError("max_steps must be a positive integer")
    if accuracy_mode not in ("strict", "token"):
        raise ValueError(f"Unknown accuracy mode {accuracy_mode}")
    if not 0 <= conf_atol < float("inf"):
        raise ValueError("conf_atol must be finite and nonnegative")
    t0 = time.perf_counter()
    os.environ.setdefault("PYPTO_RUNTIME_LOG", "WARNING")
    if host_trace:
        os.environ["SIMPLER_DEVICE_STRACE_ENABLE"] = "1"
    wd = (workdir or default_workdir()).resolve()
    mdir = (model_dir or default_model_dir()).resolve()
    pp_dir = (prepacked_dir or (wd / "prepacked")).resolve()
    art_root = (artifacts_root or (wd / "artifacts")).resolve()
    snap_dir = Path(snapshot_dir).resolve()
    devices = parse_device_ids(device, WORLD_SIZE)

    LOG.detail("ACCURACY", LOG.text("读取快照元数据、请求槽位与 MTP 状态", "Reading snapshot metadata, request slots and MTP state"))
    manifest, dspark_state, host_meta = load_snapshot_metadata(snap_dir)
    request_config = request_config or {}
    _check_request_config(request_config, manifest, performance=False)
    resolved_engram = snapshot_engram_mode(manifest)
    _check_decode_positions(manifest, dspark_state, host_meta, request_config.get("dataset_dir"))
    LOG.detail("ACCURACY", LOG.text("核验参考轨迹的快照标识、步数与顺序", "Checking the reference trace ID, step count and order"))
    ref_trace = load_reference_trace(snap_dir, manifest)
    ref_steps = ref_trace["steps"]
    check_state = "snapshot_id" in manifest
    geom = manifest["pool_geometry"]

    serving_batch = int(geom["serving_decode_batch"])
    resolved_tp = int(geom.get("lm_head_tp", lm_head_tp if lm_head_tp is not None else 8))
    if lm_head_tp is not None and resolved_tp != lm_head_tp:
        raise ValueError(f"Snapshot requires LM-head TP={resolved_tp}, got {lm_head_tp}")
    if engram_mode is not None and resolved_engram != engram_mode:
        raise ValueError(f"Snapshot requires Engram mode {resolved_engram}, got {engram_mode}")
    # Token-mode regression tests compare new consumers to the original signed-off
    # token stream. Keep strict numerical replay tied to the producing source.
    tables, hash_identity = _snapshot_tables(mdir, manifest, host_meta, resolved_engram, directory=snap_dir,
                                              performance=accuracy_mode == "token",
                                              dataset_dir=request_config.get("dataset_dir"))
    expected_checkpoint = manifest.get("dump_config", {}).get("checkpoint_identity")
    context = ref_trace.get("sample_context") if check_state and expected_checkpoint else None
    if context and (
        not sample_enabled(context["custom"]) or not context["prompt"]
        or context["prompt"] != sample_line(context["prompt"]) or len(context["prompt"]) > 240
    ):
        context = None
    answer = None
    if context:
        slot = int(host_meta["slot_ids"][0, 0])
        current_token = int(dspark_state["state_tokens"][0, slot, 0])
        anchor = context.get("prefill_token_id")
        if manifest.get("warmup_steps") == 0 and anchor is None:
            anchor = current_token
        if anchor is not None:
            prefix = [anchor, *context.get("warmup_token_ids", [])]
            if prefix[-1] != current_token or len(prefix) != geom["dump_seq_lens"][0] - geom["prompt_tokens"]:
                raise ValueError("Sample prefix disagrees with the serving snapshot")
        answer = _VerifiedAnswer(mdir, context, resolved_engram, anchor)
    sample = None
    reqs_per_rank = int(geom["requests_per_rank"])
    if not 1 <= reqs_per_rank <= serving_batch:
        raise ValueError("Snapshot requests per rank must fit the serving batch and be positive")
    tokens = TokenCheck(reqs_per_rank, load_json(mdir / "config.json").get("eos_token_id"))

    cfg = EvalCaseConfig(
        ep_mode=8,
        eplb=False,
        global_batch=serving_batch * WORLD_SIZE,
        routing_mode="real",
        accept_control=False,
        lm_head_tp=resolved_tp,
        weight_bank_size=40,
        draft_weight_bank_size=3,
        engram_mode=resolved_engram,
        packed_routed_weights=packed_routed_weights,
    )
    resolved_art = _resolve_artifact_dir(art_root, cfg, explicit_dir=artifact_dir)
    LOG.detail("CHECK", LOG.text("精度入口与快照配置一致", "Accuracy program matches the snapshot configuration")
               + f"  ·  TP{resolved_tp}  ·  {resolved_engram}  ·  {len(ref_steps)} " + LOG.text("步", "steps"))

    pool_geom = PoolAllocationGeometry(
        window_pages_per_source=int(geom["window_pages_per_source"]),
        c2a_pages_per_source=int(geom["c2a_pages_per_source"]),
        c1a_pages_per_source=int(geom["c1a_pages_per_source"]),
        state_slots_per_source=int(geom["state_slots_per_source"]),
        draft_blocks_per_layer=int(geom["draft_blocks_per_layer"]),
        req_window_pages=int(geom["req_window_pages"]),
        req_c2a_pages=int(geom["req_c2a_pages"]),
        req_c1a_pages=int(geom["req_c1a_pages"]),
        req_draft_pages=int(geom["req_draft_pages"]),
        max_seq_len=int(geom["max_seq_len"]),
    )

    steps_to_run = min(len(ref_steps), max_steps) if max_steps is not None else len(ref_steps)
    out_dir = (output_dir or (wd / "results" / f"accuracy_{snap_dir.name}")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t = LOG.text
    LOG.banner(t("精度校验  ·  原生 EP8，真实权重", "Accuracy verification  ·  native EP8, real weights"), {
        t("模型配置", "Model"): f"EPLB {_report_switch(False)}  ·  LM-head TP{resolved_tp}  ·  Engram {resolved_engram}",
        t("输入长度", "Input"): f"{geom['prompt_tokens']:,} tokens",
        t("每卡请求", "Requests/card"): reqs_per_rank,
        t("精度判据", "Accuracy mode"): accuracy_mode,
        t("解码步数", "Decode steps"): steps_to_run,
        t("快照", "Snapshot"): str(snap_dir), t("编译产物", "Artifact"): str(resolved_art),
        t("设备", "Devices"): list(devices),
    })

    step_reports: list[dict[str, Any]] = []
    all_passed = True
    step0_hidden_metrics: dict[str, Any] = {}
    session_telemetry: dict[str, Any] = {}

    from scripts.v41_dspark_eval.host_log import accuracy_log

    pipelined = (
        os.getenv("V41_EVAL_VERSION_MODE") == "latest" and check_state and steps_to_run > 1
        and manifest.get("dump_config", {}).get("decode_anchor") == "last_prompt_token"
        and set(STATE_FEEDBACK.values()) <= set(load_json(resolved_art / "manifest.json")["param_names"])
        and _static_accuracy_inputs(ref_steps[:steps_to_run])
    )
    trace_path = out_dir / "accuracy.strace.log"
    capture = accuracy_log(trace_path) if host_trace else nullcontext()
    with capture, StandaloneDSparkSession(
        resolved_art,
        devices=devices,
        model_dir=mdir,
        prepacked_dir=pp_dir,
        pool_geom=pool_geom,
        engram_tables=tables,
        pipelined=pipelined,
    ) as session:
        session.load_exact_snapshot(snap_dir, manifest, dspark_state, host_meta)
        if context:
            kind = LOG.text("输入末尾", "Prompt tail") if context["prompt_is_excerpt"] else LOG.text("问题", "Question")
            LOG.info("PROMPT", f"rank 0 / {LOG.text('请求', 'request')} 0 · {kind}  {context['prompt']}")
        LOG.detail("ACCURACY", t("开始解码，逐请求收集有效输出 token。", "Decoding and collecting accepted tokens per request."))

        history = None
        if pipelined:
            LOG.info("ACCURACY", t("双缓冲异步提交，逐步保存真实解码状态。",
                                   "Two ordered submissions with per-step state snapshots."))
            history = _replay_accuracy(session, ref_steps[:steps_to_run], reqs_per_rank)
            # Cross-check the final snapshot against all six resident tensors
            # independently, after the last handle has retired.
            live = active_decode_state(session.read_device_buffer, ref_steps[steps_to_run - 1]["inputs"]["slot_ids"],
                                       reqs_per_rank)
            _check_final_feedback(history[-1][1], live)
            intervals = [interval for _, _, interval in history[1:]]
            LOG.info("ACCURACY", t("首步后 Host 结果间隔中位数", "Host result interval after step one, median")
                     + f" {median(intervals):.3f} ms")

        for step_idx in range(steps_to_run):
            rec = ref_steps[step_idx]
            inp = rec["inputs"]
            ref_out = rec["outputs"]

            if history is None:
                _set_accuracy_inputs(session.host_buffers, inp)
                t_s = time.perf_counter()
                session.step()
                step_ms = (time.perf_counter() - t_s) * 1000.0
                outputs = session.host_buffers
            else:
                outputs, state, step_ms = history[step_idx]

            act_widths = outputs["active_widths"][:, :reqs_per_rank]
            ref_widths = ref_out["active_widths"][:, :reqs_per_rank]
            act_counts = outputs["accepted_counts"][:, :reqs_per_rank]
            ref_counts = ref_out["accepted_counts"][:, :reqs_per_rank]
            act_ids = outputs["accepted_ids"][:, :reqs_per_rank]
            ref_ids = ref_out["accepted_ids"][:, :reqs_per_rank]
            act_last = outputs["last_sampled"][:, :reqs_per_rank]
            ref_last = ref_out["last_sampled"][:, :reqs_per_rank]
            act_draft = outputs["draft_ids"][:, :reqs_per_rank]
            ref_draft = ref_out["draft_ids"][:, :reqs_per_rank]
            act_committed = outputs["committed"][:, :reqs_per_rank]
            ref_committed = ref_out["committed"][:, :reqs_per_rank]
            act_conf = outputs["confidences"][:, :reqs_per_rank]
            ref_conf = ref_out["confidences"][:, :reqs_per_rank]

            if (ref_counts < 1).any() or (ref_counts > ref_widths).any() or (ref_widths > DECODE_SEQ).any():
                raise ValueError(f"Reference step {step_idx} has invalid acceptance counts or widths")
            tokens.append(tokens.actual, act_ids, act_counts)
            tokens.append(tokens.reference, ref_ids, ref_counts)
            widths_ok = _tensor_exact(act_widths, ref_widths)
            counts_ok = _tensor_exact(act_counts, ref_counts)
            ids_ok = _tensor_exact(act_ids, ref_ids)
            last_ok = _tensor_exact(act_last, ref_last)
            draft_ok = _tensor_exact(act_draft, ref_draft)
            committed_ok = _tensor_exact(act_committed, ref_committed)
            conf_m = _float_metrics(act_conf, ref_conf)
            if step_idx == 0:
                for name, rows in (("target_hidden_padded", reqs_per_rank * DECODE_SEQ),
                                   ("draft_head_hidden", reqs_per_rank)):
                    if name in ref_out:
                        read = session.read_first_hidden if pipelined else session.read_device_buffer
                        actual = read(name)[:, :rows]
                        step0_hidden_metrics[name] = _float_metrics(actual, ref_out[name][:, :rows])
            hidden_ok = step_idx != 0 or all(m["exact"] for m in step0_hidden_metrics.values())
            state_mismatches = []
            state_conf_error = 0.0
            if check_state:
                if history is None:
                    state = active_decode_state(session.read_device_buffer, inp["slot_ids"], reqs_per_rank)
                tokens.compare_drafts(rec["post_state"], ref_committed, state, act_committed)
                for name, actual in state.items():
                    expected = rec["post_state"][name]
                    if name == "mtp_confidence_pool":
                        metrics = _float_metrics(actual, expected)
                        state_conf_error = metrics["max_abs_err"]
                        if not metrics["exact"]:
                            state_mismatches.append(name)
                    elif not _tensor_exact(actual, expected):
                        state_mismatches.append(name)
            exact_outputs = widths_ok and counts_ok and ids_ok and last_ok and draft_ok and committed_ok
            state_ok = not (set(state_mismatches) - {"mtp_confidence_pool"}) and state_conf_error <= conf_atol
            step_ok = exact_outputs and hidden_ok and state_ok and conf_m["max_abs_err"] <= conf_atol
            if not step_ok:
                if all_passed and answer and answer.emitted:
                    LOG.info("WARNING", t("停止展示。以上仅为已核对的前缀，本次报告将省略回答。",
                                          "Stopped streaming. Only the prefix matched. The report will omit the answer."))
                all_passed = False
            if answer and all_passed:
                count = int(act_counts[0, 0])
                answer.append(act_ids[0, 0, :count].tolist(), step_idx + 1, final=step_idx + 1 == steps_to_run)

            step_entry: dict[str, Any] = {
                "step": step_idx,
                "passed": step_ok,
                "exact": step_ok and conf_m["exact"] and not state_mismatches,
                "post_state_exact": not state_mismatches if check_state else None,
                "post_state_mismatches": state_mismatches if check_state else None,
                "mtp_confidences_max_abs_err": state_conf_error if check_state else None,
                "confidences_exact": conf_m["exact"],
                "active_widths_exact": widths_ok,
                "accepted_counts_exact": counts_ok,
                "accepted_ids_exact": ids_ok,
                "last_sampled_exact": last_ok,
                "draft_ids_exact": draft_ok,
                "committed_exact": committed_ok,
                "confidences_max_abs_err": conf_m["max_abs_err"],
                "mean_accepted_tokens": round(float(act_counts.float().mean().item()), 4),
                ("host_result_interval_ms" if pipelined else "step_wall_ms"): round(step_ms, 4),
            }
            if not step_ok and sample_enabled(True):
                step_entry["sample_mismatch"] = {
                    "actual_counts_r0": act_counts[0].tolist(),
                    "ref_counts_r0": ref_counts[0].tolist(),
                    "actual_ids_r0": act_ids[0].tolist(),
                    "ref_ids_r0": ref_ids[0].tolist(),
                    "actual_draft_r0": act_draft[0].tolist(),
                    "ref_draft_r0": ref_draft[0].tolist(),
                }
            step_reports.append(step_entry)

        if answer and all_passed:
            sample = answer.result()
            if sample:
                label = t("预热后续写片段", "Post-warmup continuation") if answer.anchor is None else t("模型回答", "Model response")
                LOG.info("OUTPUT", f"rank 0 / {LOG.text('请求', 'request')} 0 · {label} ({resolved_engram})  {sample['text']}")
            else:
                LOG.info("OUTPUT", LOG.text("未检测到可读的连续文本，略过示例。", "No readable continuation to show."))
        session_telemetry = dict(session.telemetry)

    report_data = {
        "passed": all_passed,
        "token_check": tokens.result(),
        "mtp_draft_topk": tokens.draft_result(),
        "snapshot_dir": str(snap_dir),
        "artifact_dir": str(resolved_art),
        "prompt_tokens": int(geom["prompt_tokens"]),
        "dump_seq_lens": list(geom["dump_seq_lens"]),
        "requests_per_rank": reqs_per_rank,
        "global_active_requests": reqs_per_rank * WORLD_SIZE,
        "serving_decode_batch": serving_batch,
        "engram_mode": resolved_engram,
        "engram_hash_identity": hash_identity,
        "engram_layer_rows": list(ENGRAM_LAYER_ROWS),
        "lm_head_tp": resolved_tp,
        "ep_mode": 8,
        "eplb": False,
        "routing_mode": "real",
        "checkpoint_identity": manifest.get("dump_config", {}).get("checkpoint_identity"),
        "model_source_identity": manifest.get("dump_config", {}).get("model_source_identity"),
        "conf_atol": conf_atol,
        "verified_steps": steps_to_run,
        "post_state_checked": check_state,
        "replay_mode": "ordered_two_inflight" if pipelined else "synchronous",
        "host_buffer_slots": 2 if pipelined else 1,
        "post_state_source": "step_feedback" if pipelined else "device_readback" if check_state else None,
        "snapshot_id": manifest.get("snapshot_id"),
        "dataset_id": manifest.get("dump_config", {}).get("dataset_id"),
        "prompt_sha256": manifest.get("dump_config", {}).get("prompt_sha256"),
        "passed_steps": sum(1 for s in step_reports if s["passed"]),
        "exact_match_steps": sum(1 for s in step_reports if s["exact"]),
        "step0_hidden_metrics": step0_hidden_metrics,
        "steps": step_reports,
        "telemetry": session_telemetry,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    if pipelined:
        report_data["host_interval_median_ms"] = median(intervals)
    if host_trace:
        report_data["trace_sha256"] = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    report_data["expert_counts"] = {"target": cfg.expert_topology.target_logical_experts,
                                    "draft": cfg.expert_topology.draft_logical_experts}
    report_data["consumer_identity"] = source_tree_identity(repo_root() / "models/deepseek_v4_1_flash")
    if accuracy_mode == "token":
        # Capture the actual emitted IDs even when strict diagnostics disagree.
        # Neither the prompt nor the reference IDs are needed in the public sample.
        report_data["emitted_ids"] = tokens.actual
        if "decode_anchor" in manifest["dump_config"]:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(mdir / "tokenizer.json"))
            expected = prompt_bank.question_answers()
            for answer_text, ids in zip(expected, tokens.reference, strict=True):
                if len(ids) != 2 or ids[-1] not in tokens.eos or tokenizer.decode(ids[:1]) != answer_text:
                    raise ValueError("Serving reference must emit the expected digit and EOS")
            report_data["answers"] = [tokenizer.decode(ids[:1]) for ids in tokens.actual]
            report_data["decode_anchor"] = "last_prompt_token"
        if sample_enabled(True):
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(mdir / "tokenizer.json"))
            for index, ids in enumerate(tokens.actual):
                text = sample_line(tokenizer.decode(ids))
                LOG.info("TOKENS", f"rank {index // reqs_per_rank} / request {index % reqs_per_rank} · {text or ids}")
    report_data = select_accuracy(report_data, accuracy_mode)
    if sample:
        report_data["generation_sample"] = sample
    elif not context and not (accuracy_mode == "token" and sample_enabled(True)):
        LOG.detail("OUTPUT", t("没有可展示的提示词记录或已关闭展示，报告将跳过生成示例。",
                               "Prompt metadata is unavailable or display is disabled. Omitting the output example."))
    report_data["environment"] = collect_environment_provenance(model_dir=mdir, workdir=wd)
    report_data["devices"] = list(devices)
    save_json(out_dir / "accuracy_result.json", report_data)
    save_json(out_dir / "accuracy_report.json", _accuracy_summary(report_data))
    LOG.detail("REPORT", t("精度记录已保存  ", "Accuracy result saved  ") + str(out_dir / "accuracy_result.json"))
    LOG.info("RESULT" if report_data["passed"] else "ERROR",
             _accuracy_line(report_data) + "  ·  " + fmt_duration(report_data["elapsed_sec"]))
    if not report_data["passed"]:
        LOG.info("ERROR", t("诊断记录  ", "Diagnostics  ") + str(out_dir / "accuracy_result.json"))
    if draft := report_data.get("mtp_draft_topk"):
        LOG.info("WARNING" if draft["warning"] else "ACCURACY", _draft_line(draft))
    if emit_report:
        prov = report_data["environment"]
        report_paths = generate_timestamped_report(
            out_dir,
            provenance=prov,
            accuracy_result=report_data,
            command_line=command_line,
        )
        report_data["report_paths"] = report_paths
    return report_data


def _test_accuracy() -> None:
    """Exercise verdicts with one live request in nonzero slot 1 on each simulated rank."""
    from unittest.mock import Mock, patch

    from scripts.v41_dspark_eval.data_io import CACHE_POOL_NAMES
    from scripts.v41_dspark_eval.serving_dump import (
        DEFAULT_SAMPLE_QUESTION, _sample_prompt, active_decode_state, load_reference_trace, sample_line,
    )

    # Different step sizes, ignored padding, matching EOS, short prefixes and the 64-ID boundary.
    def append(check, streams, ids):
        row = torch.tensor([*ids, *([-1] * (DECODE_SEQ - len(ids)))]).repeat(WORLD_SIZE, 1, 1)
        check.append(streams, row, torch.full((WORLD_SIZE, 1), len(ids)))

    check = TokenCheck(1, [1, 99])
    append(check, check.actual, [2])
    append(check, check.actual, [3, 4])
    append(check, check.reference, [2, 3, 4])
    assert not check.result()["passed"]
    append(check, check.actual, [1, 8])
    append(check, check.reference, [1, 9])
    assert check.result()["passed"] and check.result()["matched_tokens"] == WORLD_SIZE * 4
    check.actual[0][-1] = 99
    assert check.result()["requests"][0]["first_mismatch"] == 4
    check = TokenCheck(1, 1)
    for streams in (check.actual, check.reference):
        append(check, streams, [2])
    state = {
        "mtp_logprobs_pool": torch.arange(12.0).repeat(WORLD_SIZE, 1, 3, 1),
        "mtp_logprobs_index_pool": torch.arange(12).repeat(WORLD_SIZE, 1, 3, 1),
        "mtp_token_ids_pool": torch.full((WORLD_SIZE, 1, 3), 11),
    }
    published = torch.ones(WORLD_SIZE, 1)
    actual = {k: v.clone() for k, v in state.items()}
    actual["mtp_logprobs_index_pool"][..., -2:] += 100
    actual["mtp_token_ids_pool"][..., 0] = 111
    check.compare_drafts(state, published, actual, published)
    assert check.draft_result() == {"k": 10, "rows": WORLD_SIZE, "overlap": 0.8, "warning": True}
    for streams, extra in ((check.actual, 6), (check.reference, 7)):
        for _ in range(15):
            append(check, streams, [3, 4, 5, 6])
        append(check, streams, [3, 4, 5, extra])
    assert check.result()["passed"] and check.result()["matched_tokens"] == WORLD_SIZE * 64
    check.actual[3][63] += 1
    assert not check.result()["passed"] and check.result()["requests"][3]["first_mismatch"] == 64

    geometry = dict.fromkeys((
        "window_pages_per_source", "c2a_pages_per_source", "c1a_pages_per_source", "state_slots_per_source",
        "draft_blocks_per_layer", "req_window_pages", "req_c2a_pages", "req_c1a_pages", "req_draft_pages",
        "max_seq_len", "requests_per_rank", "prompt_tokens",
    ), 1)
    geometry.update(serving_decode_batch=2, dump_seq_lens=[2] * WORLD_SIZE, engram_mode=DEFAULT_ENGRAM_MODE)
    chat = dict(question_only=True, sample_question_sha256=hashlib.sha256(DEFAULT_SAMPLE_QUESTION.encode()).hexdigest())
    manifest = {
        "pool_geometry": geometry, "verify_steps": 1, "snapshot_id": "test", "dump_config": chat,
        "pool_layouts": {name: {"storage": "host"} for name in CACHE_POOL_NAMES},
    }
    inputs = {name: torch.ones(WORLD_SIZE, 2, dtype=torch.int32) for name in (
        "slot_ids", "generations", "target_window_table", "target_c2a_table", "target_c1a_table",
        "c2a_index_block_table", "c1a_index_block_table", "state_block_table", "draft_table",
        "sampling_temperatures", "sampling_top_ps", "sampling_seeds", "attention_num_tokens", "moe_num_tokens",
    )}
    inputs["slot_ids"][:, 1] = -1
    for name in inputs:
        if name.endswith("_table"):
            inputs[name] = torch.zeros(WORLD_SIZE, 2, 1, dtype=torch.int32)
    outputs = {name: torch.ones(WORLD_SIZE, 2, dtype=torch.int32) for name in (
        "active_widths", "accepted_counts", "accepted_ids", "last_sampled", "draft_ids", "committed",
    )}
    outputs["accepted_ids"] = torch.ones(WORLD_SIZE, 2, DECODE_SEQ, dtype=torch.int32)
    outputs["confidences"] = torch.ones(WORLD_SIZE, 2, DSPARK_SPEC_TOKENS)
    device = {
        "target_hidden_padded": torch.ones(WORLD_SIZE, 8, 4),
        "draft_head_hidden": torch.ones(WORLD_SIZE, 2, 3, 4),
        "state_tokens": torch.ones(WORLD_SIZE, 2, 4, dtype=torch.int64),
        "state_meta": torch.ones(WORLD_SIZE, 2, 9, dtype=torch.int32),
        "mtp_token_ids_pool": torch.ones(WORLD_SIZE, 9, dtype=torch.int32),
        "mtp_confidence_pool": torch.ones(WORLD_SIZE, 9),
        "mtp_logprobs_index_pool": torch.ones(WORLD_SIZE, 9, 2, dtype=torch.int32),
        "mtp_logprobs_pool": torch.full((WORLD_SIZE, 9, 2), float("-inf")),
    }
    session = Mock(host_buffers={**inputs, **outputs}, telemetry={}, read_device_buffer=device.__getitem__)
    step = {
        "step": 0, "inputs": inputs,
        "outputs": {**outputs, **{name: device[name] for name in ("target_hidden_padded", "draft_head_hidden")}},
        "post_state": active_decode_state(device.__getitem__, inputs["slot_ids"], 1),
    }
    with tempfile.TemporaryDirectory() as tmp, patch.dict(globals(), {
        "LOG": Mock(text=LOG.text), "_resolve_artifact_dir": Mock(return_value=Path(tmp)),
        "_snapshot_tables": Mock(return_value=(None, "test-hash")),
        "StandaloneDSparkSession": Mock(return_value=nullcontext(session)),
    }):
        root = Path(tmp)
        save_json(root / "config.json", {"eos_token_id": 1})
        trace = root / "reference_trace.pt"
        (root / "pools").mkdir()
        for name in CACHE_POOL_NAMES:
            (root / "pools" / (name + ".lz4b")).touch()
        torch.save({"state_meta": device["state_meta"], "state_tokens": device["state_tokens"]}, root / "dspark_state.pt")
        torch.save(inputs, root / "host_meta.pt")
        save_json(root / "manifest.json", manifest)

        def evaluate(**options):
            options.setdefault("model_dir", root)
            options.setdefault("request_config", dict(question_only=True, sample_question=DEFAULT_SAMPLE_QUESTION))
            return run_accuracy_eval(snapshot_dir=root, output_dir=root, emit_report=False, **options)

        for invalid in ({"steps": [], "verify_steps": 0}, {"steps": [step], "verify_steps": 1}):
            torch.save(invalid, trace)
            assert not snapshot_ready(root)
            try:
                load_reference_trace(root, manifest)
            except ValueError:
                continue
            raise AssertionError("Accepted an empty or unrelated reference trace")
        torch.save({"steps": [step], "verify_steps": 1, "snapshot_id": "test"}, trace)
        assert snapshot_ready(root)
        for bad_limit in (0, -1):
            try:
                evaluate(max_steps=bad_limit)
            except ValueError:
                continue
            raise AssertionError("Accepted a nonpositive step limit")
        device["state_meta"][0, 0, STATE_COMMITTED] += 1
        assert evaluate()["exact_match_steps"] == 1
        for name, index in (
            ("state_meta", (0, 1, STATE_COMMITTED)), ("mtp_token_ids_pool", (0, 6)),
            ("target_hidden_padded", (0, 0, 0)), ("draft_head_hidden", (0, 0, 0, 0)),
        ):
            device[name][index] += 1
            assert not evaluate()["passed"], name
            device[name][index] -= 1
        outputs["confidences"][0, 0, 0] -= 5e-5
        tolerated = evaluate()
        assert tolerated["passed"] and tolerated["exact_match_steps"] == 0
        assert not evaluate(conf_atol=0)["passed"]
        relaxed = evaluate(conf_atol=0, accuracy_mode="token")
        assert relaxed["passed"] and not relaxed["strict_passed"] and relaxed["passed_steps"] == 0
        assert not select_accuracy(relaxed, "strict")["passed"]
        assert relaxed["token_check"]["matched_tokens"] == WORLD_SIZE
        summary = load_json(root / "accuracy_report.json")
        assert summary["passed"] and summary["token_check"] == relaxed["token_check"]
        assert "steps" not in summary and "strict_passed" not in summary
        assert load_json(root / "accuracy_result.json")["steps"] == relaxed["steps"]
        assert "max_abs_err" not in str(LOG.method_calls)
        assert "conf_atol" not in str(LOG.method_calls)
        outputs["accepted_ids"][7, 0, 0] = 2
        failed = evaluate(accuracy_mode="token")
        assert not failed["passed"] and failed["token_check"]["passed_requests"] == 7
        assert failed["token_check"]["requests"][7]["first_mismatch"] == 1
        outputs["accepted_ids"][7, 0, 0] = 1
        # Legacy summaries require complete, ordered ID and count equality evidence.
        from unittest import TestCase

        with TestCase().assertRaisesRegex(ValueError, "accuracy_result.json"):
            select_accuracy(summary, "strict")
        legacy = {k: v for k, v in tolerated.items() if k not in ("token_check", "accuracy_mode", "strict_passed")}
        legacy.update(checkpoint_identity=checkpoint_identity(root), model_source_identity="test-source")
        manifest.update(engram_hash_identity="test-hash", dump_config={
            "checkpoint_identity": legacy["checkpoint_identity"], "model_source_identity": "test-source",
        })
        save_json(root / "manifest.json", manifest)
        torch.save({"snapshot_id": "test", "engram_hash_identity": "test-hash", "steps": [step], "verify_steps": 1}, trace)
        assert select_accuracy(legacy, "token", root, root)["token_check"]["passed"]
        for field in ("accepted_counts_exact", "accepted_ids_exact"):
            missing = dict(legacy, steps=[dict(legacy["steps"][0], **{field: False})])
            with TestCase().assertRaisesRegex(ValueError, "Insufficient token"):
                select_accuracy(missing, "token", root, root)
        with TestCase().assertRaisesRegex(ValueError, "snapshot_id"):
            select_accuracy(dict(legacy, snapshot_id="other"), "token", root, root)
        del manifest["engram_hash_identity"]
        manifest["dump_config"] = chat
        del manifest["snapshot_id"], step["post_state"]
        save_json(root / "manifest.json", manifest)
        torch.save({"steps": [step], "verify_steps": 1}, trace)
        assert snapshot_ready(root) and not evaluate()["post_state_checked"]

        from tokenizers import Tokenizer, models

        # Stand-in vocabulary and host buffers exercise the same path as real device readback.
        labels = ["<unk>", "<end>", "The", "cache", "avoids", "repeating", "earlier", "work."]
        vocab = {word: index for index, word in enumerate(labels)}
        Tokenizer(models.WordLevel(vocab)).save(str(root / "tokenizer.json"))
        assert not sample_line("unsafe\x1b[31m") and not sample_line("unsafe\u202etext")
        assert not _readable_continuation("l-wer__q Text_ xyz_r, BN B GC, DEF K")
        assert _readable_continuation("缓存可以避免对已有内容重复计算。")
        adapter = Mock()
        adapter.apply_chat_template.side_effect = lambda messages, **kw: messages[0]["content"]
        adapter.encode.side_effect = lambda text: list(text.encode())
        prompt = [65] * 256
        with patch.dict(os.environ):
            os.environ.pop("V41_EVAL_SHOW_SAMPLE", None)
            assert _sample_prompt(adapter, prompt, None, custom_context=True) is None
            assert _sample_prompt(adapter, prompt.copy(), "Private question", custom_context=False) is None
            with patch.dict(os.environ, V41_EVAL_SHOW_SAMPLE="1"):
                private = _sample_prompt(adapter, prompt.copy(), "Private question", custom_context=False)
                assert private["custom"] and private["prompt"] == "Private question"
            context = _sample_prompt(adapter, prompt, DEFAULT_SAMPLE_QUESTION, custom_context=False)
            assert len(prompt) == 256 and bytes(prompt).endswith(context["prompt"].encode())
            manifest.update(
                snapshot_id="test", verify_steps=2, dump_config=dict(chat, checkpoint_identity=checkpoint_identity(root)),
            )
            save_json(root / "manifest.json", manifest)
            steps = []
            for index, ids in enumerate(([2, 3, 4, -1], [5, 6, 7, 1])):
                expected = dict(step["outputs"])
                expected["accepted_ids"] = torch.tensor(ids).repeat(WORLD_SIZE, 2, 1)
                expected["active_widths"] = torch.full((WORLD_SIZE, 2), 4)
                expected["accepted_counts"] = torch.full((WORLD_SIZE, 2), 3 + index)
                steps.append({
                    "step": index, "inputs": inputs, "outputs": expected,
                    "post_state": active_decode_state(device.__getitem__, inputs["slot_ids"], 1),
                })
            torch.save({"steps": steps, "verify_steps": 2, "snapshot_id": "test", "sample_context": context}, trace)

            def replay():
                records = iter(steps)
                session.step.side_effect = lambda: session.host_buffers.update(next(records)["outputs"])
                return evaluate(model_dir=root)

            sample = replay()["generation_sample"]
            stream = _VerifiedAnswer(root, context, "host-full", 2)
            stream.append([3, 4], 1)
            stream.append([5, 6, 7, 1], 2)
            stream.append([2, 3], 3)
            anchored = stream.result()
            assert anchored["text"] == sample["text"] and anchored["prefill_token_id"] == 2
            assert anchored["token_ids"] == list(range(3, 8))
            assert anchored["stop_reason"] == "eos"
            warm = _VerifiedAnswer(root, dict(context, warmup_token_ids=[3, 4]), "device-full", 2)
            warm.append([5, 6, 7, 1], 1)
            assert warm.result()["text"] == anchored["text"]
            assert warm.result()["token_ids"] == [5, 6, 7]
            assert warm.emitted == warm.result()["text"]
            aborted = _VerifiedAnswer(root, context, "device-full", None)
            aborted.append([2, 3, 99, 7], 1)
            aborted.append([4, 5, 6, 7], 2)
            assert not aborted.ids[2:] and aborted.stop == "special"
            short = _VerifiedAnswer(root, context, "device-full", 3)
            short.append([1, 4], 1)
            assert short.result()["text"] == "cache" and short.result()["token_ids"] == []
            assert not _readable_continuation(")))", complete_answer=True)
            assert _readable_continuation("42", complete_answer=True)
            assert _readable_continuation("Paris, France.", complete_answer=True)
            with patch.object(sys, "argv", ["eval.py", "run", "--sample-question", "-private request", "--no-show-sample"]):
                assert "private request" not in _command_line()
            with patch.object(sys, "argv", ["eval.py", "run", "--sample-question", "--skip-perf"]):
                assert "--skip-perf" in _command_line()
            for key in ("--prompts-file", "--ep8-prompts-file"):
                with patch.object(sys, "argv", ["eval.py", "run", key, "/private/a", key + "=/private/b"]):
                    assert "/private" not in _command_line() and _command_line().count("<redacted>") == 2
            assert sample["text"] == " ".join(labels[2:]) and sample["token_ids"] == list(range(2, 8))
            device["state_meta"][0, 1, STATE_COMMITTED] += 1
            assert "generation_sample" not in replay()
            device["state_meta"][0, 1, STATE_COMMITTED] -= 1
            os.environ["V41_EVAL_SHOW_SAMPLE"] = "0"
            assert "generation_sample" not in replay()


# ---------------------------------------------------------------------------
# Performance sweep on physical EP8 with optional per-rank expert equivalence
# ---------------------------------------------------------------------------

def _populate_synthetic_128k_state(
    session: StandaloneDSparkSession,
    *,
    per_rank_batch: int,
    compiled_batch: int,
    start_pos: int,
    max_seq_len: int,
) -> None:
    """Populate valid synthetic-layout 128K KV cache & DSpark state (only when --synthetic-kv is set)."""
    from models.deepseek_v4_1_flash.quant import unpack_quantized_cache

    B = per_rank_batch
    B_tbl = compiled_batch
    g = session.pool_geom
    LOG.info("KVCACHE", LOG.text("初始化合成 KV 缓存", "Initializing synthetic KV pools")
             + f"  start_pos={start_pos}  B/rank={B}  compiled={B_tbl}")
    for pool_name in ("window_cache_pool", "compressed_cache_pool", "draft_window_cache"):
        shape = session.concrete_shapes[pool_name]
        compressed = pool_name == "compressed_cache_pool"
        buf = torch.full(shape, 0x21 if compressed else 0x20, dtype=torch.uint8)
        _, factors = unpack_quantized_cache(buf, compressed)
        factors.fill_(1.0)
        copy_cpu_to_stacked(buf, session.device_buffers[pool_name], session.worker)
        del buf

    idx_buf = torch.full(session.concrete_shapes["index_cache_pool"], 0x21, dtype=torch.uint8)
    copy_cpu_to_stacked(idx_buf, session.device_buffers["index_cache_pool"], session.worker)
    del idx_buf

    idx_sc = torch.empty(session.concrete_shapes["index_cache_scale_pool"], dtype=torch.float8_e8m0fnu)
    idx_sc.view(torch.uint8).fill_(127)
    copy_cpu_to_stacked(idx_sc, session.device_buffers["index_cache_scale_pool"], session.worker)
    del idx_sc

    st_buf = torch.zeros(session.concrete_shapes["state_cache_pool"], dtype=torch.float32)
    copy_cpu_to_stacked(st_buf, session.device_buffers["state_cache_pool"], session.worker)
    del st_buf

    win_tbl = torch.full((WORLD_SIZE, B_tbl, g.req_window_pages), g.window_pages_per_source - 1, dtype=torch.int32)
    c2a_tbl = torch.full((WORLD_SIZE, B_tbl, g.req_c2a_pages), g.c2a_pages_per_source - 1, dtype=torch.int32)
    c1a_tbl = torch.full((WORLD_SIZE, B_tbl, g.req_c1a_pages), g.c1a_pages_per_source - 1, dtype=torch.int32)
    dr_tbl = torch.full((WORLD_SIZE, 3, B_tbl, g.req_draft_pages), g.draft_blocks_per_layer - 1, dtype=torch.int32)
    st_bt = torch.full((WORLD_SIZE, B_tbl, 1), g.state_slots_per_source - 1, dtype=torch.int32)

    win_tbl[:, :B] = torch.arange(B * g.req_window_pages, dtype=torch.int32).reshape(1, B, g.req_window_pages)
    c2a_tbl[:, :B] = torch.arange(B * g.req_c2a_pages, dtype=torch.int32).reshape(1, B, g.req_c2a_pages)
    c1a_tbl[:, :B] = torch.arange(B * g.req_c1a_pages, dtype=torch.int32).reshape(1, B, g.req_c1a_pages)
    dr_tbl[:, :, :B] = torch.arange(B * g.req_draft_pages, dtype=torch.int32).reshape(1, 1, B, g.req_draft_pages)
    st_bt[:, :B, 0] = torch.arange(B, dtype=torch.int32).unsqueeze(0)

    slot_ids = torch.full((WORLD_SIZE, B_tbl), -1, dtype=torch.int32)
    slot_ids[:, :B] = torch.arange(B, dtype=torch.int32).unsqueeze(0)
    gens = torch.zeros((WORLD_SIZE, B_tbl), dtype=torch.int32)
    gens[:, :B] = 1
    session.host_buffers["slot_ids"].copy_(slot_ids)
    session.host_buffers["generations"].copy_(gens)
    session.host_buffers["target_window_table"].copy_(win_tbl)
    session.host_buffers["target_c2a_table"].copy_(c2a_tbl)
    session.host_buffers["target_c1a_table"].copy_(c1a_tbl)
    session.host_buffers["c2a_index_block_table"].copy_(c2a_tbl)
    session.host_buffers["c1a_index_block_table"].copy_(c1a_tbl)
    session.host_buffers["state_block_table"].copy_(st_bt)
    session.host_buffers["draft_table"].copy_(dr_tbl)
    session.host_buffers["sampling_temperatures"].fill_(0.3)
    session.host_buffers["sampling_top_ps"].fill_(0.95)
    session.host_buffers["sampling_seeds"].copy_(
        torch.arange(B_tbl, dtype=torch.int64).unsqueeze(0).expand(WORLD_SIZE, B_tbl)
    )
    session.host_buffers["attention_num_tokens"].fill_(B * DECODE_SEQ)
    session.host_buffers["moe_num_tokens"].fill_(B * DECODE_SEQ)

    vocab = 129280
    st_tokens = torch.full((WORLD_SIZE, B_tbl, DECODE_SEQ), 100, dtype=torch.int64)
    st_meta = torch.zeros((WORLD_SIZE, B_tbl, 16), dtype=torch.int32)
    st_meta[:, :B, STATE_VALID] = 1
    st_meta[:, :B, STATE_GENERATION] = 1
    st_meta[:, :B, STATE_ANCHOR] = start_pos
    st_meta[:, :B, STATE_COMMITTED] = start_pos
    st_meta[:, :B, STATE_DRAFT_COUNT] = 3
    st_meta[:, :B, STATE_LIMIT] = max_seq_len
    st_meta[:, :B, STATE_ENGRAM_HISTORY_START : STATE_ENGRAM_HISTORY_START + STATE_ENGRAM_HISTORY_WIDTH] = 42

    pool_rows = session.concrete_shapes["mtp_token_ids_pool"][1]
    compact_k = session.concrete_shapes["mtp_logprobs_index_pool"][2]
    mtp_ids = torch.full((WORLD_SIZE, pool_rows), vocab - 1, dtype=torch.int32)
    mtp_ids[:, 3 : (B + 1) * 3] = 100
    mtp_conf = torch.ones((WORLD_SIZE, pool_rows), dtype=torch.float32)
    mtp_idx = torch.arange(compact_k, dtype=torch.int32).view(1, 1, -1).expand(WORLD_SIZE, pool_rows, -1).clone()
    mtp_idx[:, :, 0] = vocab - 1
    mtp_idx[:, 3 : (B + 1) * 3, 0] = 100
    mtp_lp = torch.full((WORLD_SIZE, pool_rows, compact_k), float("-inf"), dtype=torch.float32)
    mtp_lp[:, :, 0] = 0.0

    copy_cpu_to_stacked(st_tokens, session.device_buffers["state_tokens"], session.worker)
    copy_cpu_to_stacked(st_meta, session.device_buffers["state_meta"], session.worker)
    copy_cpu_to_stacked(mtp_ids, session.device_buffers["mtp_token_ids_pool"], session.worker)
    copy_cpu_to_stacked(mtp_conf, session.device_buffers["mtp_confidence_pool"], session.worker)
    copy_cpu_to_stacked(mtp_idx, session.device_buffers["mtp_logprobs_index_pool"], session.worker)
    copy_cpu_to_stacked(mtp_lp, session.device_buffers["mtp_logprobs_pool"], session.worker)
    session.telemetry["kv_cache"] = {
        "mode": "synthetic",
        "crc32_verified": False,
        "bytes_per_card": int(session.telemetry.get("hbm_per_card_bytes", {}).get("kv_cache_pools", 0)),
        "total_bytes_8cards": int(session.telemetry.get("hbm_per_card_bytes", {}).get("kv_cache_pools", 0)) * WORLD_SIZE,
        "elapsed_sec": 0.0,
    }


def _check_perf_slots(initial: torch.Tensor, final: torch.Tensor, accepted: torch.Tensor) -> None:
    """Verify each request's state advancement after all timed device calls."""
    expected = initial.long() + accepted.sum(dim=0)
    batch = expected.shape[1]
    live = final[:, :batch]
    if (not bool((live[:, :, STATE_VALID] == 1).all())
            or not torch.equal(live[:, :, STATE_ANCHOR].long(), expected)
            or not torch.equal(live[:, :, STATE_COMMITTED].long(), expected)):
        raise RuntimeError("Native decode did not advance every request by its recorded acceptance count")


def _replay_perf(
    session: StandaloneDSparkSession, accept_plan: torch.Tensor, warmup: int, *,
    gap: ReplayGap | None = None,
) -> tuple[list[float], list[float], list[float], list[int]]:
    """Validate each result before its Host buffers can be reused."""
    total_steps, ranks, batch = accept_plan.shape
    rounds = total_steps - warmup
    timings: list[float] = []
    accepted: list[float] = []
    widths: list[float] = []
    t = LOG.text
    pipelined = len(session.host_slots) == 2
    label = t("结果间隔 ", "Result interval ") if pipelined or gap is not None else t("主机 ", "Host ")
    started = time.perf_counter()

    def prepare(index, slot):
        buf = session.host_slots[slot]["forced_accept_counts"]
        buf.zero_()
        buf[:, :batch].copy_(accept_plan[index])

    def submit(index, slot):
        prepare(index, slot)
        return session.submit_step(slot)

    def consume(index, slot, elapsed_ms):
        nonlocal started
        outputs = session.host_slots[slot]
        counts = outputs["accepted_counts"]
        active = outputs["active_widths"][:, :batch]
        if batch < counts.shape[1] and bool((counts[:, batch:] != 0).any()):
            raise RuntimeError("Inactive padding slot committed tokens unexpectedly")
        if bool((active != DECODE_SEQ).any()):
            raise RuntimeError(f"Missing active verification rows at step {index}")
        if not torch.equal(counts[:, :batch], accept_plan[index]):
            raise RuntimeError(f"Per-request acceptance diverged from plan at step {index}")
        step_acc = float(counts[:, :batch].float().mean().item())
        step_wid = float(active.float().mean().item())
        detail = label + f"{elapsed_ms:.2f} ms  ·  " + t("接受数 ", "Accepted ") + f"{step_acc:.3f}"
        if index < warmup:
            LOG.info("WARMUP", f"{index + 1}/{warmup}  " + detail)
            started = time.perf_counter()
            return
        timings.append(elapsed_ms)
        accepted.append(step_acc)
        widths.append(step_wid)
        n = index - warmup + 1
        LOG.progress(
            "PERF", n, rounds, f"B{batch} · GB{batch * ranks}  " + t("测量 ", "Round ") + f"{n}/{rounds}",
            elapsed_sec=time.perf_counter() - started, extra=detail + f"  ·  s={step_wid:.2f}",
        )

    if pipelined:
        from scripts.v41_dspark_eval.replay import replay_steps

        results = replay_steps(total_steps, submit, consume, gap=gap or ReplayGap())
    elif gap is not None:
        results = []
        previous = time.monotonic_ns()
        for index in range(total_steps):
            if gap.starts_burst(index):
                gap.wait_after(previous)
            prepare(index, 0)
            session.step()
            ready = time.monotonic_ns()
            results.append(ready)
            consume(index, 0, (ready - previous) / 1e6)
            previous = ready
    else:
        results = []
        for index in range(total_steps):
            prepare(index, 0)
            before = time.perf_counter()
            session.step()
            consume(index, 0, (time.perf_counter() - before) * 1000)
    return timings, accepted, widths, results


def run_single_batch_perf(
    *,
    global_batch: int,
    trace_root: Path | None = None,
    ep_mode: int = 64,
    hbm_gib_per_card: int = DEFAULT_HBM_GIB_PER_CARD,
    eplb: bool | None = None,
    routing_mode: str | None = None,
    accept_control: bool = True,
    target_accept_rate: float = DEFAULT_TARGET_ACCEPT_RATE,
    lm_head_tp: int = 1,
    weight_bank_size: int = 40,
    draft_weight_bank_size: int = 3,
    engram_mode: str = DEFAULT_ENGRAM_MODE,
    packed_routed_weights: bool = True,
    eplb_max_replicas: int = 8,
    enable_chip_swimlane: int = 0,
    warmup: int = 3,
    rounds: int = 10,
    device_gap: str = "off",
    snapshot_dir: Path | None = None,
    dataset_dir: str | None = None,
    custom_prompt_sha256: str | None = None,
    synthetic_kv: bool = False,
    synthetic_weights: bool = False,
    zero_engram: bool = False,
    start_pos: int = PERF_CONTEXT_TOKENS,
    artifacts_root: Path | None = None,
    model_dir: Path | None = None,
    prepacked_dir: Path | None = None,
    workdir: Path | None = None,
    device: str = "0,1,2,3,4,5,6,7",
) -> dict[str, Any]:
    """Execute one complete benchmark case for a single global DP8 batch size on 8x A5."""
    if eplb is None:
        eplb = DEFAULT_PERF_EPLB
    if routing_mode is None:
        routing_mode = "balanced" if ep_mode == 64 else "real"
    _check_perf_acceptance(accept_control, target_accept_rate)
    _check_single_dispatch(enable_chip_swimlane)
    t_case = time.perf_counter()
    bootstrap_python_paths()
    os.environ["SIMPLER_DEVICE_STRACE_ENABLE"] = "1"
    if warmup < 0 or rounds <= 0:
        raise ValueError("warmup must be nonnegative and rounds must be positive")
    wd = (workdir or default_workdir()).resolve()
    mdir = (model_dir or default_model_dir()).resolve()
    pp_dir = (prepacked_dir or (wd / "prepacked")).resolve()
    art_root = (artifacts_root or (wd / "artifacts")).resolve()
    devices = parse_device_ids(device, WORLD_SIZE)
    per_rank_batch = global_batch // WORLD_SIZE
    device_gap = parse_device_gap(device_gap)
    gap = replay_gap(device_gap, per_rank_batch)

    cfg = EvalCaseConfig(
        ep_mode=ep_mode,
        eplb=eplb,
        global_batch=global_batch,
        routing_mode=routing_mode,
        accept_control=accept_control,
        lm_head_tp=lm_head_tp,
        weight_bank_size=weight_bank_size,
        draft_weight_bank_size=draft_weight_bank_size,
        engram_mode=engram_mode,
        packed_routed_weights=packed_routed_weights,
        enable_chip_swimlane=enable_chip_swimlane,
        eplb_max_replicas=eplb_max_replicas,
    )
    if zero_engram and cfg.engram_storage != "device":
        raise ValueError("--zero-engram is only supported for synthetic device table benchmarks")
    total_steps = warmup + rounds
    compiled_batch = cfg.compiled_per_rank_batch
    topo = cfg.expert_topology

    if synthetic_kv:
        headroom = (total_steps + 4) * DECODE_SEQ + BLOCK_SIZE
        max_seq_len = ((start_pos + headroom + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
        req_prefix_pages = (max_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        req_win_pages = 3
        pool_geom = PoolAllocationGeometry(
            window_pages_per_source=per_rank_batch * req_win_pages + 1,
            c2a_pages_per_source=per_rank_batch * req_prefix_pages + 1,
            c1a_pages_per_source=per_rank_batch * req_prefix_pages + 1,
            state_slots_per_source=per_rank_batch + 1,
            draft_blocks_per_layer=per_rank_batch * req_win_pages + 1,
            req_window_pages=req_win_pages,
            req_c2a_pages=req_prefix_pages,
            req_c1a_pages=req_prefix_pages,
            req_draft_pages=req_win_pages,
            max_seq_len=max_seq_len,
        )
        manifest = expanded_plan = None
        tables = build_engram_hash_tables(mdir, mode=engram_mode)
        hash_identity = engram_hash_identity(tables)
        kv_source_label = f"synthetic_{start_pos}"
        actual_context_tokens = start_pos
    else:
        if snapshot_dir is None:
            raise ValueError("--snapshot-dir is required unless --synthetic-kv is explicitly passed")
        snap_resolved = Path(snapshot_dir).resolve()
        manifest, dspark_state, host_meta = load_snapshot_metadata(snap_resolved)
        required = {"requests_per_rank": EP8_SOURCE_REQUESTS} if ep_mode == 8 else {}
        if custom_prompt_sha256:
            recorded = manifest["dump_config"]
            if (dataset_dir or recorded.get("dataset_id") or recorded.get("prompt_sha256") != custom_prompt_sha256
                    or recorded.get("background_dataset_id") != prompt_bank.default_directory().name
                    or not (recorded.get("sample_question_sha256") or recorded.get("prompts_file_sha256"))):
                raise ValueError("Changed custom performance snapshot")
        else:
            dataset_dir = dataset_dir or str(prompt_bank.default_directory())
            required["dataset_dir"] = dataset_dir
            _check_request_config(required, manifest, performance=True)
        _check_decode_positions(manifest, dspark_state, host_meta)
        tables, hash_identity = _snapshot_tables(
            mdir, manifest, host_meta, engram_mode, directory=snap_resolved, performance=ep_mode != WORLD_SIZE,
            dataset_dir=dataset_dir,
        )
        LOG.detail("KVCACHE", LOG.text(f"规划每卡 {per_rank_batch} 个请求的独立 KV 页面",
                                       f"Planning disjoint KV pages for {per_rank_batch} requests per card"))
        expanded_plan = build_expanded_batch_plan(
            manifest, dspark_state, host_meta,
            target_per_rank_batch=per_rank_batch,
            compiled_per_rank_batch=compiled_batch,
            extra_decode_steps=total_steps + 4,
        )
        pool_geom = PoolAllocationGeometry(
            window_pages_per_source=expanded_plan.window_pages_per_source,
            c2a_pages_per_source=expanded_plan.c2a_pages_per_source,
            c1a_pages_per_source=expanded_plan.c1a_pages_per_source,
            state_slots_per_source=expanded_plan.state_slots_per_source,
            draft_blocks_per_layer=expanded_plan.draft_blocks_per_layer,
            req_window_pages=expanded_plan.req_window_pages,
            req_c2a_pages=expanded_plan.req_c2a_pages,
            req_c1a_pages=expanded_plan.req_c1a_pages,
            req_draft_pages=expanded_plan.req_draft_pages,
            max_seq_len=expanded_plan.max_seq_len,
        )
        kv_source_label = str(snap_resolved)
        actual_context_tokens = int(manifest["pool_geometry"]["prompt_tokens"])

    artifact_dir = _resolve_artifact_dir(art_root, cfg)
    accept_plan = _accept_schedule(warmup, rounds, per_rank_batch, target_accept_rate)
    planned_rate = float(accept_plan[warmup:].double().mean())
    if not bool((accept_plan.sum(dim=(1, 2)) == target_accept_rate * global_batch).all()):
        raise RuntimeError(f"Acceptance plan does not meet the target of {target_accept_rate} on every step")
    t = LOG.text
    mode = _ep_label({"ep_mode": ep_mode})
    LOG.banner(t("性能测试", "Performance") + f"  ·  {mode}  ·  B{per_rank_batch}  ·  GB{global_batch}", {
        t("每卡请求 / 验证行", "Requests / verify rows per card"): f"{per_rank_batch} / {per_rank_batch * DECODE_SEQ}",
        t("专家与路由", "Experts and routing"): f"EPLB {_report_switch(eplb)}  ·  "
            + t("目标 ", "Target ") + f"{topo.target_logical_experts}/{topo.target_local_physical_slots}"
            + t("  ·  草稿 ", "  ·  Draft ") + f"{topo.draft_logical_experts}/{topo.draft_local_physical_slots}  ·  {routing_mode}",
        t("权重", "Weights"): t("合成", "Synthetic") if synthetic_weights else t("真实", "Real"),
        "Engram / LM-head": f"{engram_mode} / TP{lm_head_tp}",
        t("每步接受数", "Acceptance"): (
            t("目标 / 计划 ", "Target / planned ") + f"{target_accept_rate:.5f} / {planned_rate:.5f}"),
        t("输入", "Inputs"): f"{actual_context_tokens:,} tokens  ·  {kv_source_label}",
        t("预热 / 测量", "Warmup / measured"): f"{warmup} / {rounds}",
        t("设备", "Devices"): list(devices), t("编译产物", "Artifact"): str(artifact_dir),
    })

    if LOG.verbose:
        target_total = int(accept_plan[warmup:].sum())
        LOG.detail("CONFIG", t(f"测量计划覆盖 {global_batch * rounds} 个请求步，预计接受 {target_total} 个 token。",
                               f"Measurement plan covers {global_batch * rounds} request-steps and {target_total} accepted tokens."))
    if per_rank_batch < compiled_batch:
        LOG.detail("CHECK", t("第二个槽位停用，每轮检查是否意外提交 token。",
                              "Slot 1 is inactive. Every round checks for unintended commits."))
    from pypto.runtime.bench import (
        _STRACE_LOG_LEVEL,
        _parse_stats_from_strace,
    )
    from pypto.runtime.log_config import configure_log, current_level

    pipelined = os.getenv("V41_EVAL_VERSION_MODE") == "latest"
    case_info = {
        "replay_mode": gap.mode(pipelined),
        "host_buffer_slots": 2 if pipelined else 1,
        "host_timing": "result_interval" if pipelined else "run_duration",
        "case_key": cfg.case_key,
        "artifact_case_key": cfg.artifact_case_key,
        "ep_mode": ep_mode,
        "physical_ep": WORLD_SIZE,
        "equivalent_ep": ep_mode != WORLD_SIZE,
        "devices": list(devices),
        "eplb_max_replicas": eplb_max_replicas,
        "packed_routed_weights": packed_routed_weights,
        "enable_chip_swimlane": enable_chip_swimlane,
        "zero_engram": zero_engram,
        "eplb": eplb,
        "target_logical_experts": topo.target_logical_experts,
        "target_local_physical_slots": topo.target_local_physical_slots,
        "draft_logical_experts": topo.draft_logical_experts,
        "draft_local_physical_slots": topo.draft_local_physical_slots,
        "routing_mode": routing_mode,
        "engram_mode": engram_mode,
        "engram_hash_identity": hash_identity,
        "engram_layer_rows": list(ENGRAM_LAYER_ROWS),
        "snapshot_engram_mode": snapshot_engram_mode(manifest) if manifest else None,
        "lm_head_tp": lm_head_tp,
        "weight_bank_size": weight_bank_size,
        "draft_weight_bank_size": draft_weight_bank_size,
        "synthetic_weights": synthetic_weights,
        "kv_source": kv_source_label,
        "snapshot_id": manifest.get("snapshot_id") if manifest else None,
        **({"dataset_id": manifest["dump_config"]["dataset_id"]} if dataset_dir else {}),
        "snapshot_requests_per_rank": manifest["pool_geometry"]["requests_per_rank"] if manifest else None,
        "checkpoint_identity": manifest.get("dump_config", {}).get("checkpoint_identity") if manifest else None,
        "model_source_identity": manifest.get("dump_config", {}).get("model_source_identity") if manifest else None,
        "prompt_sha256": manifest.get("dump_config", {}).get("prompt_sha256") if manifest else None,
        "dump_seq_lens": manifest["pool_geometry"]["dump_seq_lens"] if manifest else None,
        "context_tokens": actual_context_tokens,
        "global_batch": global_batch,
        "per_rank_batch": per_rank_batch,
        "compiled_per_rank_batch": compiled_batch,
        "batch_unit": "per_card",
        "mtp_pool_rows_per_rank": max(MIN_MTP_SLOTS, compiled_batch + 1) * DSPARK_SPEC_TOKENS,
        "per_rank_verify_rows": per_rank_batch * DECODE_SEQ,
        "warmup": warmup,
        "rounds": rounds,
        "accept_control": accept_control,
        "target_accept_rate": target_accept_rate,
        "planned_accept_rate": planned_rate,
        "hbm_budget_bytes": hbm_gib_per_card * (1 << 30),
    }

    if device_gap != "off":
        case_info.update(device_gap=device_gap, gap_burst_steps=gap.burst_steps, gap_pause_ms=gap.pause_ms,
                         host_timing="result_interval")
        LOG.info("CONFIG", _gap_label(case_info))

    session_telemetry: dict[str, Any] = {}

    prior_level = current_level()
    configure_log(_STRACE_LOG_LEVEL)
    try:
        from scripts.v41_dspark_eval.host_log import throughput_log, timing_log

        with throughput_log(trace_root, per_rank_batch) as strace_log:
            try:
                with timing_log(strace_log):
                    session = StandaloneDSparkSession(
                        artifact_dir,
                        devices=devices,
                        model_dir=mdir,
                        prepacked_dir=pp_dir,
                        pool_geom=pool_geom,
                        engram_tables=tables,
                        synthetic_weights=synthetic_weights,
                        zero_engram=zero_engram,
                        pipelined=pipelined,
                    )
                    plan = session.planned_hbm_per_card()
                    case_info["hbm_plan"] = plan
                    if plan["estimated_total_with_ring"] > case_info["hbm_budget_bytes"]:
                        skipped = {**case_info, "status": "skipped_hbm"}
                        LOG.info("HBM", _hbm_skip_line(skipped))
                        return skipped
                    LOG.detail("HBM", t("分配前核算，每卡常驻张量与运行堆 ", "Resident tensors and runtime heap per card ")
                               + f"{fmt_gb(plan['estimated_total_with_ring'])} / {hbm_gib_per_card} GiB")
                    with session:
                        target_panel = session.param_raw_shapes["routed_w1"][-1]
                        draft_panel = session.param_raw_shapes["draft_routed_w1"][-1]
                        LOG.detail("CONFIG", t("路由权重面板字节数（目标 / 草稿）", "Routed panel bytes (target / draft)")
                                   + f"  {target_panel} / {draft_panel}")
                        if synthetic_kv:
                            _populate_synthetic_128k_state(
                                session,
                                per_rank_batch=per_rank_batch,
                                compiled_batch=compiled_batch,
                                start_pos=start_pos,
                                max_seq_len=pool_geom.max_seq_len,
                            )
                        else:
                            session.load_expanded_snapshot(snapshot_dir, manifest, expanded_plan, host_meta)

                        LOG.detail("RUN", t("输入已就绪，开始解码。预热轮不计入统计。",
                                            "Inputs ready. Starting decode. Warmup is excluded from statistics."))
                        replay = _replay_perf(
                            session, accept_plan, warmup, gap=gap if device_gap != "off" else None,
                        )
                        host_round_ms, measured_accepted_counts, measured_active_widths, results = replay
                        if results:
                            case_info["host_result_monotonic_ns"] = results
                        initial = (torch.full((WORLD_SIZE, per_rank_batch), start_pos, dtype=torch.int32)
                                   if synthetic_kv else expanded_plan.state_meta[:, :per_rank_batch, STATE_ANCHOR])
                        _check_perf_slots(initial, session.read_device_buffer("state_meta"), accept_plan)
                        LOG.detail("CHECK", t(
                            f"已核验 {global_batch} 个请求的解码位置，每卡 {per_rank_batch} 个活跃槽位。",
                            f"Verified positions for {global_batch} requests, {per_rank_batch} live slots per card.",
                        ))
                        session_telemetry = dict(session.telemetry)
            except BaseException:
                if strace_log.is_file():
                    tail_lines = strace_log.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
                    print("=== Captured stderr tail before failure ===", file=sys.stderr, flush=True)
                    print("\n".join(tail_lines), file=sys.stderr, flush=True)
                    print("=== End captured stderr tail ===", file=sys.stderr, flush=True)
                raise

            LOG.detail("TIMING", t("解析设备轨迹，按逻辑卡序聚合各轮调度。", "Parsing device traces by logical rank and measured round."))
            log_text = strace_log.read_text(encoding="utf-8", errors="replace")
            case_info["trace_sha256"] = hashlib.sha256(strace_log.read_bytes()).hexdigest()
            stats = _parse_stats_from_strace(log_text, rounds=rounds, warmup=warmup, distributed=True)
            strace_timing = extract_per_rank_device_ms(
                stats, warmup=warmup, rounds=rounds, log_text=log_text, devices=devices,
            )
            LOG.detail("CHECK", t(
                f"设备轨迹已确认，{rounds} 轮测量中每卡每轮均只调用一次整批解码。",
                f"Trace verified one full-batch decode per card in each of {rounds} measured rounds.",
            ))
    finally:
        configure_log(prior_level)

    actual_accept_rate = sum(measured_accepted_counts) / max(1, len(measured_accepted_counts))
    actual_width = sum(measured_active_widths) / max(1, len(measured_active_widths))
    host_median_ms = median(host_round_ms)
    if device_gap != "off":
        case_info["host_step_mean_ms"] = round(sum(host_round_ms) / rounds, 4)

    if strace_timing.get("source") != "none":
        fastest_ms = float(strace_timing["fastest_rank_median_ms"])
        slowest_ms = float(strace_timing["slowest_rank_median_ms"])
        collective_ms = float(strace_timing["collective_step_median_ms"])
        timing_source = str(strace_timing["source"])
    else:
        LOG.info("WARNING", t("设备计时不可用，改用主机时延", "Device timing unavailable, using host time")
                 + f"  ({strace_timing['fallback_reason']})")
        fastest_ms = slowest_ms = collective_ms = host_median_ms
        timing_source = "host_wall_ms"

    if actual_accept_rate != target_accept_rate:
        raise RuntimeError(f"Measured acceptance {actual_accept_rate} differs from target {target_accept_rate}")
    tpot_fastest_ms = fastest_ms / actual_accept_rate
    tpot_slowest_ms = slowest_ms / actual_accept_rate
    global_tps_slowest = (global_batch * actual_accept_rate) / (slowest_ms / 1000.0)
    per_card_tps_slowest = global_tps_slowest / WORLD_SIZE
    global_tps_fastest = (global_batch * actual_accept_rate) / (fastest_ms / 1000.0)
    per_card_tps_fastest = global_tps_fastest / WORLD_SIZE

    result = {
        **case_info,
        "status": "measured",
        "target_routed_panel_bytes": target_panel,
        "draft_routed_panel_bytes": draft_panel,
        "decode_calls_per_step": 1,
        "verified_requests": global_batch,
        "measured_accept_rate": round(actual_accept_rate, 8),
        "measured_active_width": round(actual_width, 4),
        "timing_source": timing_source,
        "fastest_rank_median_ms": round(fastest_ms, 4),
        "slowest_rank_median_ms": round(slowest_ms, 4),
        "collective_step_median_ms": round(collective_ms, 4),
        "host_wall_median_ms": round(host_median_ms, 4),
        "host_launch_skew_median_ms": strace_timing.get("host_launch_skew_median_ms"),
        "tpot_fastest_ms": round(tpot_fastest_ms, 4),
        "tpot_slowest_ms": round(tpot_slowest_ms, 4),
        "global_tok_per_s_slowest": round(global_tps_slowest, 2),
        "per_card_tok_per_s_slowest": round(per_card_tps_slowest, 2),
        "global_tok_per_s_fastest": round(global_tps_fastest, 2),
        "per_card_tok_per_s_fastest": round(per_card_tps_fastest, 2),
        "strace": strace_timing,
        "telemetry": session_telemetry,
        "case_elapsed_sec": round(time.perf_counter() - t_case, 2),
    }

    if device_gap != "off" and not _device_metrics(result):
        raise RuntimeError("Device gap experiment requires complete Device wall timing")
    if LOG.verbose:
        _show_rounds(result, include_medians=False)
    LOG.info("SUMMARY", _perf_line(result))
    _show_device_row(result)
    return result


# ---------------------------------------------------------------------------
# Automated, Schema-Stable, Unambiguous, Timestamped Report Generator
# ---------------------------------------------------------------------------

def _engram_scope(row: dict[str, Any]) -> str:
    """Classify archived 16M measurements using their recorded layout, never current defaults."""
    table = (row.get("telemetry") or {}).get("engram") or {}
    if row.get("engram_mode") == "deepinfer" or table.get("mode") == "deepinfer" or table.get("table_rows") == 16_000_000:
        return "reduced-16m"
    if row.get("zero_engram") or table.get("zero_fill"):
        return "synthetic"
    if row.get("engram_mode") in ENGRAM_MODES:
        return "full"
    return "unknown"


def _legacy_notice() -> str:
    return LOG.text(
        "历史缩表记录。每层仅使用 1,600 万行且改变了哈希映射。精度仅表示两套缩表实现的回放一致性，"
        "时延和吞吐不能代表完整模型。",
        "Historical reduced-table run. Only 16 million rows per layer were used with a different hash mapping. "
        "Accuracy measures agreement between two reduced-table runs. Timings do not represent the full model.",
    )


def _token_line(check: dict) -> str:
    requests = f"{check['passed_requests']}/{check['total_requests']}"
    tokens = f"{check['matched_tokens']}/{check['required_tokens']}"
    return LOG.text(f"转测精度  ·  {requests} 条请求一致，{tokens} 个输出 token 一致",
                    f"Token agreement  ·  {requests} requests, {tokens} matching output tokens")


def _draft_line(row: dict) -> str:
    k, count, overlap = row["k"], row["rows"], row["overlap"]
    return LOG.text(f"MTP 草稿 Top-{k} 集合重合率 {overlap:.2%}，可比位置 {count} 个（仅诊断）",
                    f"MTP draft Top-{k} overlap {overlap:.2%} over {count} comparable positions (diagnostic only)")


def _accuracy_summary(record: dict[str, Any]) -> dict[str, Any]:
    """Keep developer-only numerical checks in the raw accuracy_result.json."""
    diagnostics = {
        "steps", "passed_steps", "exact_match_steps", "strict_passed", "step0_hidden_metrics",
        "post_state_checked", "conf_atol", "emitted_ids",
    }
    return {key: value for key, value in record.items() if key not in diagnostics}


def _accuracy_line(result: dict[str, Any]) -> str:
    t = LOG.text
    verdict = t("精度通过", "Accuracy passed") if result["passed"] else t("精度失败", "Accuracy failed")
    if _engram_scope(result) == "reduced-16m":
        verdict = t("历史缩表回放一致", "Historical reduced-table replay matched") if result["passed"] else t(
            "历史缩表回放失败", "Historical reduced-table replay failed")
    if check := result.get("token_check"):
        mode = " (strict)" if result["accuracy_mode"] == "strict" else ""
        return f"{verdict}{mode}  ·  " + _token_line(check)
    return verdict + t("  ·  沿用原始判据", "  ·  Original criteria")


def _show_rounds(row: dict[str, Any], *, include_medians: bool = True) -> None:
    """Summarize completed device rounds after timing. Keep large sweeps bounded."""
    t, num = LOG.text, _report_num
    trace = row.get("strace") or {}
    source = row.get("timing_source")
    if source == "host_wall_ms" or not source:
        LOG.detail("TIMING", t("仅记录了主机耗时，缺少完整分卡计时。", "Only host time is available for this case."))
        return
    samples = trace.get("per_round_collective_ms") or []
    if samples:
        LOG.detail("TIMING", t(f"{len(samples)} 轮集体完成时延，最小 / 中位 / 最大 ",
                               f"Collective step across {len(samples)} rounds, min / median / max ")
                   + f"{min(samples):.3f} / {median(samples):.3f} / {max(samples):.3f} ms")
    medians = trace.get("per_rank_median_ms") or {}
    if medians and include_medians:
        ordered = sorted(medians, key=int)
        LOG.detail("TIMING", t("各卡中位数 (ms)  ", "Rank medians (ms)  ")
                   + "  ".join(f"R{rank} {num(medians[rank])}" for rank in ordered))
    skew = row.get("host_launch_skew_median_ms")
    if skew is not None:
        LOG.detail("TIMING", t("启动偏差中位数 ", "Median launch skew ") + f"{num(skew)} ms")


def _saved_stages(row: dict[str, Any]) -> None:
    """Describe recorded telemetry without attributing measurements to the report process."""
    t = LOG.text
    telemetry = row.get("telemetry") or {}
    environment = row.get("environment") or {}
    commit = (environment.get("repos") or {}).get("pypto_lib", {}).get("commit") or "—"
    LOG.detail("VERSION", t("测量时记录的版本 ", "Recorded revision ") + f"{commit[:12]}"
               + f"  ·  {telemetry.get('entry_name') or '—'}")
    if seconds := telemetry.get("worker_prepare_sec"):
        LOG.detail("SESSION", t("设备进程准备耗时 ", "Device worker preparation ") + fmt_duration(seconds))
    for key, tag in (("weights", "WEIGHTS"), ("engram", "ENGRAM"), ("kv_cache", "KVCACHE")):
        stage = telemetry.get(key) or {}
        if stage.get("bytes_per_card") is None or stage.get("elapsed_sec") is None:
            continue
        mode = stage.get("transfer_mode") or stage.get("mode") or key
        size = fmt_gb(stage["bytes_per_card"])
        detail = t(f"每卡 {size}  ·  记录耗时 ", f"{size}/card  ·  Recorded time ") + fmt_duration(stage["elapsed_sec"])
        if stage.get("agg_gib_per_s") is not None:
            detail += t("  ·  总带宽 ", "  ·  Aggregate ") + f"{stage['agg_gib_per_s']:.2f} GiB/s"
        LOG.detail(tag, f"{mode}  ·  {detail}")
        if key == "kv_cache" and stage.get("pools"):
            pools = stage["pools"]
            checked = sum(p.get("crc32_verified") is True for p in pools)
            LOG.detail(tag, t(f"原始记录中 {checked}/{len(pools)} 个缓存池通过 CRC32 校验",
                              f"Recorded CRC32 checks passed for {checked}/{len(pools)} pools"))
    hbm = telemetry.get("hbm_per_card_bytes") or {}
    if "resident_tensors_total" in hbm and "ring_heap_reserved" in hbm:
        LOG.detail("HBM", t("每卡常驻张量 ", "Resident tensors per card ") + fmt_gb(hbm["resident_tensors_total"])
                   + "  ·  Ring heap " + fmt_gb(hbm["ring_heap_reserved"]))


def _report_perf_row(record: dict[str, Any]) -> dict[str, Any]:
    """Project a raw measurement onto per-card metrics without mutating replay inputs."""
    row = record.copy()
    row.pop("host_wall_median_ms", None)
    for rank in ("slowest", "fastest"):
        total = row.pop(f"global_tok_per_s_{rank}", None)
        key = f"per_card_tok_per_s_{rank}"
        if row.get(key) is None and total is not None:
            # Older runs may store only aggregate throughput. Equivalent EP still uses eight cards.
            row[key] = round(total / WORLD_SIZE, 2)
    row.update(_device_metrics(row))
    return row


_WALL_LABELS = ("AICore wall", "Device wall")


def _wall_times(row: dict[str, Any]) -> dict[str, float | None]:
    """Read AICore and Device wall using the fastest complete rank median."""
    from math import isfinite

    def valid(value):
        return type(value) in (int, float) and isfinite(value) and value > 0

    source = row.get("timing_source")
    primary = row.get("fastest_rank_median_ms")
    core = primary if source == "aicore_wall_us" else None
    device = primary if source == "device_wall_us" else None
    if source == "aicore_wall_us":
        # The trace saves the second metric only when all ranks had complete samples.
        medians = (row.get("strace") or {}).get("device_wall_per_rank_median_ms")
        if isinstance(medians, dict) and len(medians) == WORLD_SIZE:
            values = [medians.get(str(i), medians.get(i)) for i in range(WORLD_SIZE)]
            if all(valid(v) for v in values):
                device = min(values)
    return {
        "aicore_wall_median_ms": core if valid(core) else None,
        "device_wall_median_ms": device if valid(device) else None,
    }


def _device_metrics(row: dict) -> dict[str, float]:
    """Use only complete Device wall timings and round after all conversions."""
    from math import isfinite

    wall = _wall_times(row)["device_wall_median_ms"]
    rate, batch = row.get("measured_accept_rate"), row.get("per_rank_batch")
    if wall is None or not rate or not isfinite(rate) or rate <= 0 or not batch:
        return {}
    tpot = wall / rate
    user = 1000 / tpot
    card = user * batch
    return {
        "device_wall_median_ms": wall,
        "device_tpot_ms": round(tpot, 4), "device_tok_s_user": round(user, 2),
        "device_tok_s_card": round(card, 2), "device_tok_s_8cards": round(card * WORLD_SIZE, 2),
    }


def _device_row(row: dict) -> list:
    metrics = _device_metrics(row)
    return [
        _ep_label(row), row.get("per_rank_batch"), row.get("measured_accept_rate"),
        _report_num(_wall_times(row)["device_wall_median_ms"], ".4f"),
        _report_num(metrics.get("device_tpot_ms"), ".4f"),
        *(_report_num(metrics.get(key), ",.2f") for key in (
            "device_tok_s_user", "device_tok_s_card", "device_tok_s_8cards",
        )),
    ]


def _show_device_row(row: dict) -> None:
    ep, batch, rate, wall, tpot, user, card, total = _device_row(row)
    if wall == "—":
        return
    LOG.info("SUMMARY", LOG.text("转测性能", "Device performance") + f"  ·  {ep} B{batch}  ·  "
             + LOG.text("接受数 ", "Accepted ") + f"{rate}  ·  Device wall {wall} ms  ·  TPOT {tpot} ms/token  ·  "
             + LOG.text("单用户 / 单卡 / 八卡 ", "User / card / 8 cards ") + f"{user} / {card} / {total} tok/s")


def _wall_line(row: dict[str, Any]) -> str:
    return "  ·  ".join(
        f"{name} {_report_num(value, '.4f')} ms"
        for name, value in zip(_WALL_LABELS, _wall_times(row).values(), strict=True)
    )


def _show_saved_results(accuracy: dict | None, perf: list, comparison: list) -> None:
    """Replay saved measurements for the report command only, never as live device activity."""
    if not LOG.verbose:
        return
    t = LOG.text
    LOG.info("REPORT", t("以下为已保存的实测记录，未重新执行推理。", "Saved measurements follow. No inference was rerun."))
    if accuracy:
        n = accuracy["verified_steps"]
        LOG.info("ACCURACY", t(f"精度回放  ·  {n} 步  ·  原生 EP8", f"Accuracy replay  ·  {n} steps  ·  native EP8")
                 + f"  ·  {_routing_label(accuracy)}  ·  EPLB {_report_switch(accuracy.get('eplb'))}")
        _saved_stages(accuracy)
    for rows, kind in ((perf, t("性能回放", "Performance replay")), (comparison, t("对照回放", "Baseline replay"))):
        for index, row in enumerate(rows, 1):
            LOG.detail("PERF", f"{kind}  [{index}/{len(rows)}]  {_perf_profile(row)}  ·  GB {row['global_batch']}"
                       + t("  ·  每卡 ", "  ·  Per card ") + str(row.get("per_rank_batch", "—")))
            if len(rows) <= 4 or index == 1:
                _saved_stages(row)
                _show_rounds(row)
            LOG.detail("PERF", t("计划 / 实测接受数 ", "Planned / actual acceptance ")
                       + _report_num(row.get("planned_accept_rate"), ".5f") + " / "
                       + _report_num(row.get("measured_accept_rate"), ".5f")
                       + f"  ·  {_wall_line(row)}  ·  TPOT {_report_num(row.get('tpot_fastest_ms'), '.4f')} ms/token")


def _perf_line(row: dict[str, Any]) -> str:
    t, num = LOG.text, _report_num
    source = row.get("timing_source")
    times = _wall_line(row)
    if source and source != "host_wall_ms":
        times = (t("最快 / 最慢卡", "Fastest / slowest rank")
                 + f" {num(row.get('fastest_rank_median_ms'))} / {num(row.get('slowest_rank_median_ms'))} ms  ·  "
                 + times)
    return "  ·  ".join((
        f"{_perf_profile(row)}  B{row.get('per_rank_batch', '—')} · GB{row['global_batch']}",
        t("接受数 ", "Accepted ") + num(row.get("measured_accept_rate"), ".5f"),
        times, f"TPOT {num(row.get('tpot_fastest_ms'), '.4f')} ms",
        t("每卡 DPS ", "DPS/card ") + num(row.get("per_card_tok_per_s_fastest"), ",.2f") + " tok/s",
        source or "—",
    ))


def _terminal_performance(rows: list[dict[str, Any]]) -> None:
    """Group results by timing domain so a host fallback cannot look like a device measurement."""
    from scripts.v41_dspark_eval.data_io import _cells

    t, num = LOG.text, _report_num
    for source in dict.fromkeys(row.get("timing_source") for row in rows):
        effective = source == "effective_us"
        table = [["EP", t("路由", "Routing"), "EPLB", t("每卡 B", "B/card"), "GB",
                  t("接受数", "Accepted"), *(["Effective (ms)"] if effective else []),
                  *[f"{name} (ms)" for name in _WALL_LABELS],
                  "TPOT", t("每卡 DPS (tok/s)", "DPS/card (tok/s)")]]
        for row in rows:
            if row.get("timing_source") != source:
                continue
            table.append([
                _ep_label(row), _routing_label(row), _report_switch(row.get("eplb")),
                str(row.get("per_rank_batch", "—")), str(row["global_batch"]),
                num(row.get("measured_accept_rate"), ".5f"),
                *([num(row.get("slowest_rank_median_ms"), ".4f")] if effective else []),
                *(num(value, ".4f") for value in _wall_times(row).values()),
                num(row.get("tpot_fastest_ms"), ".4f"), num(row.get("per_card_tok_per_s_fastest"), ",.2f"),
            ])
        widths = [max(map(_cells, col)) for col in zip(*table, strict=True)]
        lines = []
        for fields in table:
            cells = []
            for i, value in enumerate(fields):
                padding = " " * (widths[i] - _cells(value))
                cells.append(value + padding if i == 0 else padding + value)
            lines.append("  ".join(cells))
        lines.insert(1, "  ".join("─" * n for n in widths))
        units = t("单步时延 ms  ·  TPOT ms/token", "Step latency ms  ·  TPOT ms/token")
        LOG.info("PERF", (source or "—") + "  ·  " + units + "\n\n" + "\n".join(lines) + "\n")


def show_summary(payload: dict[str, Any]) -> None:
    """Present the same recorded rows and rounding as the Markdown report."""
    t = LOG.text
    acc = payload.get("accuracy")
    perf = payload.get("performance") or {}
    rows = perf.get("primary", [])
    LOG.banner(t("本次评测结果", "Evaluation results") + "  ·  " + payload["report_id"])
    if payload.get("engram_scope") == "reduced-16m":
        LOG.info("WARNING", _legacy_notice())
    if acc:
        LOG.info("RESULT" if acc["passed"] else "ERROR", _accuracy_line(acc))
        if draft := acc.get("mtp_draft_topk"):
            LOG.info("WARNING" if draft["warning"] else "ACCURACY", _draft_line(draft))
        LOG.info("ACCURACY", f"{_routing_label(acc)}  ·  EPLB {_report_switch(acc.get('eplb'))}"
                 + t("  ·  自然接受", "  ·  Natural acceptance"))
    for group in _by_ep([*rows, *perf.get("skipped", [])]).values():
        row = group[0]
        LOG.info("CONFIG", _perf_profile(row) + t("  ·  快照 ", "  ·  Snapshot ")
                 + str(row.get("snapshot_id") or row.get("kv_source") or "—"))
    if rows:
        first = rows[0]
        LOG.info("SUMMARY", t(f"共 {len(rows)} 组，", f"{len(rows)} cases, ")
                 + f"{first.get('context_tokens', '—')} tokens  ·  "
                 + t("预热 / 测量 ", "Warmup / measured ") + f"{first.get('warmup', '—')} / {first.get('rounds', '—')}")
        _terminal_performance(rows)
        for row in rows:
            _show_device_row(row)
    for row in perf.get("skipped", []):
        LOG.info("HBM", _hbm_skip_line(row))
    for row in (perf.get("comparison") or {}).get("skipped", []):
        LOG.info("HBM", t("对照  ", "Baseline  ") + _hbm_skip_line(row))
    sample = (acc or {}).get("generation_sample")
    if sample and acc["passed"]:
        if sample.get("prompt"):
            LOG.info("PROMPT", sample["prompt"][-400:])
        label = t("模型回答  ", "Model answer  ") if sample.get("prompt_kind") == "question" else t("模型续写  ", "Model continuation  ")
        LOG.info("OUTPUT", label + sample["text"][:600])
    for key, filename in payload["files"].items():
        if key != "terminal_log":
            LOG.info("REPORT", f"{key.upper():<8}  {filename}")


def _row_key(row: dict[str, Any]) -> tuple[int, int]:
    return int(row["ep_mode"]), int(row["global_batch"])


def _ep_label(row: dict[str, Any]) -> str:
    ep = int(row["ep_mode"])
    if ep == WORLD_SIZE:
        return LOG.text(f"原生 EP{ep}", f"EP{ep} native")
    return LOG.text(f"等效 EP{ep}", f"EP{ep} equivalent")


def _routing_label(row: dict[str, Any]) -> str:
    mode = row.get("routing_mode")
    if mode == "real":
        return LOG.text("真实路由", "Real routing")
    if mode == "balanced":
        return LOG.text("强制均衡", "Forced balance")
    return mode or "—"


def _gap_label(row: dict[str, Any]) -> str:
    t = LOG.text
    label = t("步间隔策略 ", "Device gap policy ") + str(row["device_gap"])
    if row["gap_burst_steps"]:
        label += t(f" · 每 {row['gap_burst_steps']} 步等待 {row['gap_pause_ms']} ms",
                   f" · {row['gap_pause_ms']} ms after each {row['gap_burst_steps']}-step burst")
    else:
        label += t(" · 原生提交", " · normal submission")
    if "host_step_mean_ms" in row:
        label += t(" · Host 平均 ", " · Host mean ") + str(row["host_step_mean_ms"]) + " ms"
    return label


def _perf_profile(row: dict[str, Any]) -> str:
    sources = row.get("snapshot_requests_per_rank")
    profile = f"{_ep_label(row)}  ·  {_routing_label(row)}  ·  EPLB {_report_switch(row.get('eplb'))}"
    if sources is not None:
        profile += LOG.text(f"  ·  每卡原始请求 {sources}", f"  ·  Source requests/card {sources}")
    if row.get("device_gap"):
        profile += "  ·  " + _gap_label(row)
    return profile


def _by_ep(rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    groups: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(int(row["ep_mode"]), []).append(row)
    return groups


def _hbm_skip_line(row: dict[str, Any]) -> str:
    plan = row["hbm_plan"]
    return (
        f"{_perf_profile(row)}  B{row['per_rank_batch']} · GB{row['global_batch']}  "
        + LOG.text("显存不足，已跳过。每卡常驻张量 ", "Skipped for HBM capacity. Resident tensors per card ")
        + fmt_gb(plan["resident_tensors_total"])
        + LOG.text("，运行堆 ", ", runtime heap ") + fmt_gb(plan["ring_heap_reserved"])
        + LOG.text("，预算 ", ", budget ") + fmt_gb(row["hbm_budget_bytes"])
    )


def _matches_perf_acceptance(row: dict[str, Any]) -> bool:
    return row.get("accept_control") is True and all(
        row.get(field) == DEFAULT_TARGET_ACCEPT_RATE
        for field in ("target_accept_rate", "planned_accept_rate", "measured_accept_rate")
    )


def _is_native_result(row: dict[str, Any]) -> bool:
    batch = row.get("per_rank_batch")
    if type(batch) is not int or batch < 1 or row.get("status", "measured") != "measured":
        return False
    capacity = max(2, batch)
    rounds = row.get("rounds")
    trace = row.get("strace")
    if type(rounds) is not int or rounds < 1 or not isinstance(trace, dict):
        return False
    calls = trace.get("per_rank_dispatches_per_round")
    return (
        isinstance(calls, dict) and set(calls) == {str(rank) for rank in range(WORLD_SIZE)}
        and all(isinstance(counts, list) and len(counts) == rounds
                and all(type(n) is int and n == 1 for n in counts) for counts in calls.values())
        and row.get("batch_unit") == "per_card"
        and row.get("verified_requests") == row.get("global_batch") == batch * WORLD_SIZE
        and row.get("compiled_per_rank_batch") == capacity
        and row.get("decode_calls_per_step") == 1
        and row.get("per_rank_verify_rows") == DECODE_SEQ * batch
        and row.get("measured_active_width") == DECODE_SEQ
        and row.get("mtp_pool_rows_per_rank") == max(MIN_MTP_SLOTS, capacity + 1) * DSPARK_SPEC_TOKENS
    )


def _check_ep8_snapshot(native: dict[str, Any], shared: dict[str, Any]) -> None:
    """Accept different source requests only for a fully identified native EP8 capture."""
    if not (
        native["ep_mode"] == WORLD_SIZE and native.get("snapshot_requests_per_rank") == EP8_SOURCE_REQUESTS
        and native.get("snapshot_id") and shared.get("snapshot_id")
        and native.get("environment_identity") and native.get("input_identity")
        and native.get("context_tokens") == shared.get("prompt_tokens", shared.get("context_tokens")) == PERF_CONTEXT_TOKENS
        and not (native.get("run_options") or {}).get("synthetic_kv")
    ):
        raise ValueError("Separate KV snapshots require a dedicated 128K EP8 performance capture")
    for field in ("checkpoint_identity", "model_source_identity"):
        if not native.get(field) or native[field] != shared.get(field):
            raise ValueError(f"Separate KV snapshots must have the same {field}")


def _check_device_gap(row: dict[str, Any], policy: str) -> None:
    options = row.get("run_options") or {}
    if row.get("device_gap", "off") != policy or options.get("device_gap", policy) != policy:
        raise ValueError("Mixed device gap policies. Use a separate output directory for each sweep.")
    if policy == "off":
        if "gap_burst_steps" in row or "gap_pause_ms" in row or row.get("replay_mode") in ("paced_single", "paced_bursts"):
            raise ValueError("Missing device gap policy")
        return
    gap = replay_gap(policy, row["per_rank_batch"])
    slots = row.get("host_buffer_slots")
    if (slots not in (1, 2) or row.get("replay_mode") != gap.mode(slots == 2)
            or (row.get("gap_burst_steps"), row.get("gap_pause_ms")) != gap):
        raise ValueError("Inconsistent device gap schedule")
    if row.get("status") != "skipped_hbm":
        host = row.get("host_step_mean_ms")
        if (row.get("host_timing") != "result_interval" or type(host) not in (int, float)
                or not math.isfinite(host) or host <= 0 or not _device_metrics(row)):
            raise ValueError("Device gap replay requires measured Host intervals and Device wall")


def _check_sweep_single(rows: list[dict[str, Any]]) -> None:
    """Require one environment and validate each EP's own routing and captured inputs."""
    policy = parse_device_gap(rows[0].get("device_gap", "off")) if rows else "off"
    for row in rows:
        _check_device_gap(row, policy)
        if "per_rank_batch" in row and (type(row["per_rank_batch"]) is not int
                                       or row["per_rank_batch"] * WORLD_SIZE != row["global_batch"]):
            raise ValueError(f"Per-card batch does not match global batch for {_row_key(row)}")
        if row.get("status") == "skipped_hbm":
            plan = row.get("hbm_plan") or {}
            budget = row.get("hbm_budget_bytes", 0)
            if (not 0 < budget < plan.get("estimated_total_with_ring", 0)
                    or plan["estimated_total_with_ring"] != plan.get("resident_tensors_total", 0) + plan.get("ring_heap_reserved", 0)
                    or any(k in row for k in ("measured_accept_rate", "timing_source", "tpot_slowest_ms", "verified_requests"))):
                raise ValueError(f"Inconsistent HBM skip for {_row_key(row)}")
            continue
        if row.get("batch_unit") == "per_card" and not _is_native_result(row):
            raise ValueError(f"Expected a native batch for {_row_key(row)}")
        if row.get("target_accept_rate") == DEFAULT_TARGET_ACCEPT_RATE and not _matches_perf_acceptance(row):
            raise ValueError(f"Inconsistent acceptance in saved performance result {_row_key(row)}")
    if len({_row_key(r) for r in rows}) != len(rows):
        raise ValueError("Duplicate EP and global batch in report inputs")

    def require_same(group: list[dict[str, Any]], *fields: str) -> None:
        for field in fields:
            if any(r.get(field) != group[0].get(field) for r in group[1:]):
                raise ValueError(f"Mixed {field} in report inputs. Use a separate output directory for each sweep.")

    require_same(
        rows, "context_tokens", "engram_mode", "zero_engram", "lm_head_tp", "environment_identity",
        "accept_control", "target_accept_rate", "warmup", "rounds", "synthetic_weights",
        "weight_bank_size", "draft_weight_bank_size", "eplb_max_replicas", "packed_routed_weights",
        "enable_chip_swimlane", "engram_hash_identity", "physical_ep", "hbm_budget_bytes",
        "checkpoint_identity", "model_source_identity",
    )
    for group in _by_ep(rows).values():
        require_same(group, "eplb", "routing_mode", "target_logical_experts", "target_local_physical_slots",
                     "draft_logical_experts", "draft_local_physical_slots")
    # Only native EP8 has a separate source set. Older results combined the
    # environment and snapshot in input_identity and must keep matching it.
    snapshot_fields = (
        "input_identity", "kv_source", "snapshot_id", "snapshot_requests_per_rank", "dataset_id", "prompt_sha256",
        "dump_seq_lens",
    )
    native = [r for r in rows if r["ep_mode"] == WORLD_SIZE]
    equivalent = [r for r in rows if r["ep_mode"] != WORLD_SIZE]
    if not native or not equivalent or native[0].get("snapshot_id") == equivalent[0].get("snapshot_id"):
        require_same(rows, *snapshot_fields)
        return
    require_same(native, *snapshot_fields)
    require_same(equivalent, *snapshot_fields)
    if not all(r.get("input_identity") and not (r.get("run_options") or {}).get("synthetic_kv") for r in rows):
        raise ValueError("Separate KV snapshots require captured inputs with recorded input IDs")
    _check_ep8_snapshot(native[0], equivalent[0])


def _check_sweep(rows: list[dict[str, Any]]) -> None:
    """Validate each device-gap policy independently when a report combines sweeps."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("device_gap", "off")), []).append(row)
    for group in groups.values():
        _check_sweep_single(group)


def _load_perf_dir(perf_dir: Path) -> list[dict[str, Any]]:
    pdir = Path(perf_dir).resolve()
    summary_file = pdir / "perf_summary.json"
    gb_files = [*pdir.glob("gb[0-9]*.json"), *pdir.glob("ep[0-9]*/gb[0-9]*.json")]
    if gb_files:
        rows = [load_json(f) for f in gb_files]
    elif summary_file.is_file():
        summary = load_json(summary_file)
        rows = [*summary.get("results", []), *summary.get("skipped", [])]
    else:
        raise FileNotFoundError(f"No gb*.json or perf_summary.json found in {pdir}")
    rows.sort(key=_row_key)
    return rows


def _load_accuracy_source(path: Path) -> dict[str, Any]:
    p = Path(path).resolve()
    if p.is_file():
        return load_json(p)
    for name in ("accuracy_result.json", "accuracy_report.json"):
        cand = p / name
        if cand.is_file():
            return load_json(cand)
    raise FileNotFoundError(f"No accuracy_result.json or accuracy_report.json found under {p}")


def _report_cell(value: Any) -> str:
    """Escape untrusted table cells, including labels, paths and revision names."""
    import html

    if value is None or value == "":
        return "—"
    if isinstance(value, bool):
        return LOG.text("是", "Yes") if value else LOG.text("否", "No")
    if isinstance(value, (list, tuple)):
        return ", ".join(_report_cell(v) for v in value) or "—"
    text = html.escape(str(value), quote=False)
    for char in "\\|*[]~" + chr(96):
        text = text.replace(char, f"&#{ord(char)};")
    return "<br>".join(text.splitlines())


def _report_block(text: str, syntax: str = "text") -> str:
    """Keep literal prompts, generated tokens and commands inside one fenced block."""
    import re

    longest = max((len(s) for s in re.findall(r"~+", text)), default=0)
    fence = "~" * max(3, longest + 1)
    return f"{fence}{syntax}\n{text}\n{fence}"


def _report_table(lines: list[str], headers: str, rows: list, numeric_from: int | None = None) -> None:
    columns = headers.split("|")
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "|".join(
        "---:" if numeric_from is not None and i >= numeric_from else "---" for i in range(len(columns))
    ) + "|")
    for row in rows:
        if len(row) != len(columns):
            raise ValueError(f"Report row does not match columns {columns}")
        lines.append("| " + " | ".join(_report_cell(field) for field in row) + " |")
    lines.append("")


def _report_num(value: Any, spec: str = ".3f") -> str:
    return "—" if value is None else format(float(value), spec)


def _report_switch(value: bool | None) -> str:
    if value is None:
        return "—"
    return LOG.text("开启", "On") if value else LOG.text("关闭", "Off")


def _report_environments(lines: list[str], result: dict[str, Any]) -> None:
    """Group matching measurement environments without using the current host as a substitute."""
    t = LOG.text
    acc = result.get("accuracy")
    perf = result.get("performance") or {}
    cmp_rows = (perf.get("comparison") or {}).get("results", [])
    labels = {
        "suite": t("评测脚本", "Evaluation suite"),
        "pypto_lib": "pypto-lib", "pypto": "pypto", "simpler": "simpler",
        "pypto_serving": "pypto-serving", "pto_isa": "PTO ISA", "ptoas": "PTOAS",
    }
    status_labels = {
        "ok": t("匹配", "Matched"), "missing": t("缺失", "Missing"),
        "mismatch": t("不匹配", "Mismatch"), "unverified": t("未核验", "Unverified"),
        "dirty": t("有本地修改", "Modified"), "unpinned": t("未指定", "Unpinned"),
    }

    def versions(env: dict[str, Any]) -> None:
        if env.get("version_mode"):
            lines.extend([t("组件模式", "Component mode") + f" · `{env['version_mode']}`", ""])
        rows = []
        pins = env.get("pins") or {}
        repos = env.get("repos") or {}
        for key, label in labels.items():
            if key == "suite" and key not in repos:
                continue
            pin = pins.get(key) or {}
            repo = repos.get(key) or {}
            state = pin.get("status")
            actual = pin.get("actual") if pin else repo.get("commit")
            if repo.get("present") is False and not pin:
                state = "missing"
            rows.append([
                label, pin.get("requested"), actual, status_labels.get(state, state),
                repo.get("branch"), repo.get("dirty"), pin.get("path") or repo.get("path"),
            ])
        _report_table(lines, t(
            "组件|指定版本|实际版本或提交|核验|分支|本地修改|路径",
            "Component|Requested|Actual version or commit|Check|Branch|Modified|Path",
        ), rows)
        if recorded := pins.get("pypto", {}).get("runtime_gitlink"):
            selected = pins["simpler"]["actual"]
            lines.extend([t(
                f"PyPTO 的 runtime 子模块记录为 `{recorded}`，本次独立锁定的 simpler 为 `{selected}`。",
                f"PyPTO records `{recorded}` for runtime. This run pins simpler separately at `{selected}`.",
            ), ""])
            if native := pins["simpler"].get("native_commit"):
                lines.extend([t(f"已核验加载的 simpler 原生扩展版本 `{native}`。",
                                f"Verified the loaded simpler native extension at `{native}`."), ""])
        lib = pins.get("pypto_lib", {})
        if lib.get("status") == "ok" and lib.get("requested") != lib.get("actual"):
            lines.extend([t("pypto-lib 的实际检出提交不同，模型与 golden 源码已逐项核对，与指定提交相同。",
                            "The pypto-lib checkout differs from the pin. Its model and golden sources match the pinned revision."), ""])
        _report_table(lines, t("运行环境|记录值", "Runtime|Recorded value"), [
            [t("主机与系统", "Host and OS"), [env.get("hostname"), env.get("os")]],
            ["Python / PyTorch", [env.get("python_version"), env.get("torch_version")]],
            ["CANN / PTOAS", [env.get("cann_home"), env.get("ptoas_root")]],
            [t("模型目录", "Checkpoint"), env.get("model_dir")],
            [t("工作目录", "Working directory"), env.get("workdir")],
        ])

    groups = {}
    for role, records in [
        (t("精度", "Accuracy"), [acc] if acc else []),
        (t("性能", "Performance"), perf.get("primary") or []),
        (t("显存预检", "HBM check"), perf.get("skipped") or []),
        (t("对照", "Baseline"), cmp_rows),
    ]:
        for row in records:
            env = row.get("environment") or {}
            components = {k: v for k, v in env.items() if not k.startswith("captured_at") and k != "terminal_log"}
            key = json.dumps(components, sort_keys=True)
            group = groups.setdefault(key, {"env": env, "cases": {}, "logs": set()})
            if env.get("terminal_log"):
                group["logs"].add(env["terminal_log"])
            devices = row.get("devices") or (row.get("run_options") or {}).get("device")
            case = f"{role} · EP{row['ep_mode']}" if row.get("global_batch") else role
            if devices:
                ids = ",".join(map(str, devices)) if isinstance(devices, list) else str(devices)
                case += t(f" · 卡号 {ids}", f" · devices {ids}")
            group["cases"].setdefault(case, [])
            if row.get("global_batch"):
                group["cases"][case].append(str(row["global_batch"]))

    if groups:
        lines.extend([t("## 测量环境", "## Measurement environments"), ""])
        for group in groups.values():
            for case, batches in group["cases"].items():
                suffix = f" · GB {', '.join(batches)}" if batches else ""
                lines.append(f"- {_report_cell(case)}{_report_cell(suffix) if suffix else ''}")
            for log in sorted(group["logs"]):
                lines.append(t("- 测量日志 ", "- Measurement log ") + _report_cell(log))
            lines.append("")
            if group["env"]:
                versions(group["env"])
            else:
                lines.extend([t(
                    "这些结果未记录测量环境，无法确认测试时使用的软件版本。",
                    "These results contain no measurement environment. Their software versions are unknown.",
                ), ""])

    lines.extend([t("## 报告生成环境", "## Report generation environment"), "", t(
        "下表记录生成本报告时检测到的版本。原始测量使用的版本以上面的测量记录为准。",
        "These versions were detected when writing this report. Measurement records identify the tested versions.",
    ), ""])
    versions(result.get("environment") or {})


def _report_accuracy(lines: list[str], acc: dict[str, Any]) -> None:
    t = LOG.text
    lines.extend([t("## 精度验证", "## Accuracy verification"), ""])
    _report_table(lines, t("项目|记录值", "Setting|Recorded value"), [
        ["EP / EPLB", [_ep_label(acc) if acc.get("ep_mode") else None, _report_switch(acc.get("eplb"))]],
        [t("路由", "Routing"), _routing_label(acc)],
        ["Engram / LM-head TP", [acc.get("engram_mode"), acc.get("lm_head_tp")]],
        [t("Engram 各层有效行数", "Engram rows per layer"), acc.get("engram_layer_rows")],
        [t("Engram 哈希指纹", "Engram hash identity"), acc.get("engram_hash_identity")],
        [t("提示词长度（token）", "Prompt tokens"), acc.get("prompt_tokens")],
        [t("快照中的序列长度", "Sequence lengths at capture"), acc.get("dump_seq_lens")],
        [t("解码步数", "Decode steps"), acc.get("verified_steps")],
        [t("提交方式", "Submission mode"), acc.get("replay_mode")],
        [t("逐步状态来源", "Step state source"), acc.get("post_state_source")],
        [t("首步后 Host 结果间隔中位数 (ms)", "Median Host interval after step one (ms)"),
         acc.get("host_interval_median_ms")],
        [t("每卡请求数 / 全局请求数", "Requests per card / total"), [acc.get("requests_per_rank"), acc.get("global_active_requests")]],
        [t("KV 快照", "KV snapshot"), acc.get("snapshot_dir")],
        [t("快照标识", "Snapshot ID"), acc.get("snapshot_id")],
        [t("验证耗时", "Verification time"), fmt_duration(acc["elapsed_sec"]) if acc.get("elapsed_sec") is not None else None],
    ])
    if acc.get("decode_anchor") == "last_prompt_token":
        lines.extend([t("### 逐卡吐词", "### Generated answers by rank"), ""])
        _report_table(lines, t("卡号|参考答案|实际首字符|答案及 EOS 一致", "Rank|Answer key|Generated digit|Answer and EOS match"),
                      [[i, key, value, r["passed"]] for i, (key, value, r) in enumerate(zip(
                          prompt_bank.question_answers(), acc["answers"], acc["token_check"]["requests"], strict=True
                      ))], 0)
    if check := acc.get("token_check"):
        limit = check["limit"]
        lines.extend([t("### 转测精度", "### Token agreement"), "", _token_line(check), "",
                      t(f"各请求分别按顺序比较快照后前 {limit} 个有效输出 token ID，忽略填充和每步接受长度差异。"
                        "提前结束时，双方须在同一位置输出相同的 EOS（计入比较）。未到 EOS 且长度不足时无法通过。",
                        f"Compare the first {limit} accepted output IDs per request after capture, ignoring padding "
                        "and step boundaries. Early EOS must match at the same position and counts as a token. "
                        "A shorter prefix without EOS fails."), ""])
        if check["source"] == "verified_step_equalities":
            lines.extend([t("本表根据原始精度记录和同一快照的参考轨迹离线核算。未重新执行推理。",
                            "Derived offline from the saved accuracy record and matching reference trace. "
                            "No inference was rerun."), ""])
        _report_table(lines, t("卡号|卡内请求|实测长度|参考长度|一致数 / 应核数|首次差异位置（从 1 开始）|通过",
                               "Rank|Request|Actual length|Reference length|Matched / required|First mismatch (1-based)|Passed"),
                      [[r["rank"], r["request"], r["actual_tokens"], r["reference_tokens"],
                        f"{r['matched_tokens']} / {r['required_tokens']}", r["first_mismatch"], r["passed"]]
                       for r in check["requests"]], 0)
        if draft := acc.get("mtp_draft_topk"):
            lines.extend([t("### 草稿诊断", "### Draft diagnostic"), "", _draft_line(draft), "",
                          t("仅比较核验窗口内输出历史和此前草稿相同的已发布候选，按分数选取，忽略顺序。"
                            "该指标来自 MTP 草稿，低于 90% 提示排查，不影响判定。",
                            "Rank published MTP candidates by score and compare sets only for matching output and "
                            "prior draft prefixes within the window. Overlap below 90% is a warning only."), ""])


def _report_performance(lines: list[str], perf: dict[str, Any]) -> None:
    t, num = LOG.text, _report_num
    primary = perf["primary"]
    baseline = perf.get("comparison") or {}
    lines.extend([t("## 解码性能", "## Decode performance"), ""])
    profiles = []
    for group in _by_ep(sorted([*primary, *perf.get("skipped", [])], key=_row_key)).values():
        row = group[0]
        profiles.append([
            _ep_label(row), _routing_label(row), _report_switch(row.get("eplb")),
            row.get("eplb_max_replicas") if row.get("eplb") else None,
            row.get("snapshot_requests_per_rank"), row.get("snapshot_id"), row.get("kv_source"),
        ])
    _report_table(lines, t(
        "EP|路由|EPLB|最大副本数|每卡原始请求数|快照标识|KV 来源",
        "EP|Routing|EPLB|Max replicas|Source requests/card|Snapshot ID|KV source",
    ), profiles)
    if not primary:
        return
    first = primary[0]
    _report_table(lines, t("项目|配置", "Setting|Configuration"), [
        [t("运行入口", "Entry points"), sorted({r["telemetry"]["entry_name"] for r in primary if (r.get("telemetry") or {}).get("entry_name")})],
        [t("上下文长度（token）", "Context tokens"), first.get("context_tokens")],
        ["LM-head TP", first.get("lm_head_tp")],
        [t("Engram 模式 / 零填充", "Engram mode / zero fill"), [first.get("engram_mode"), first.get("zero_engram")]],
        [t("Engram 各层有效行数", "Engram rows per layer"), first.get("engram_layer_rows")],
        [t("Engram 哈希指纹", "Engram hash identity"), first.get("engram_hash_identity")],
        [t("合成权重 / 请求打包路由权重", "Synthetic weights / requested packed routed view"), [first.get("synthetic_weights"), first.get("packed_routed_weights")]],
        [t("权重库层数（目标 / 草稿）", "Weight banks (target / draft)"), [first.get("weight_bank_size"), first.get("draft_weight_bank_size")]],
        [t("预热 / 测量轮数", "Warmup / measured rounds"), [first.get("warmup"), first.get("rounds")]],
        [t("接受数控制 / 目标值", "Controlled acceptance / target"), [_report_switch(first.get("accept_control")), first.get("target_accept_rate")]],
    ])
    if any(r.get("snapshot_requests_per_rank") and r.get("per_rank_batch", 0) > r["snapshot_requests_per_rank"]
           for r in primary):
        lines.extend([t(
            "每卡批量超过该配置的原始请求数时，按卡循环使用快照中的解码状态，每个副本独占 KV 页面。",
            "Batches larger than the source request count reuse each card's states cyclically with private KV pages per copy.",
        ), ""])
    if any(r.get("routing_mode") == "balanced" for r in primary):
        lines.extend([t(
            "强制均衡模式保留门控权重，按固定规则分配专家 ID，仅用于性能测试。模型回答来自独立的精度验证。",
            "Forced balancing retains the gate weights and assigns expert IDs deterministically for timing only. "
            "Model output samples come from a separate accuracy check.",
        ), ""])
    if 1 in (first.get("weight_bank_size"), first.get("draft_weight_bank_size")):
        lines.extend([t(
            "权重库层数为 1 的部分复用第 0 层参数。这是性能测试配置。",
            "A one-layer weight bank reuses layer 0 parameters for this performance test.",
        ), ""])
    if any("run_identity" not in row for row in primary):
        lines.extend([t(
            "部分旧记录缺少构建标识，无法据此确认实际运行的程序版本。",
            "Some legacy measurements lack a build identifier. Their executable revision cannot be verified.",
        ), ""])
    lines.extend([t(
        "B 是每张物理卡的请求数，GB = 8 × B。等效 EP 通过调整每卡专家数模拟，通信仍在 8 卡之间进行。",
        "B counts requests per physical card. GB = 8 × B. Equivalent EP adjusts local experts and keeps communication on eight cards.",
    ), ""])
    modes = []
    for group in _by_ep(primary).values():
        row = group[0]
        modes.append([
            _ep_label(row), row.get("target_logical_experts"), row.get("target_local_physical_slots"),
            row.get("draft_logical_experts"), row.get("draft_local_physical_slots"),
            [r.get("per_rank_batch") for r in group], [r["global_batch"] for r in group],
        ])
    _report_table(lines, t(
        "EP|目标逻辑专家数|目标槽位/卡|草稿逻辑专家数|草稿槽位/卡|每卡 B|全局 GB",
        "EP|Target experts|Target slots/card|Draft experts|Draft slots/card|B/card|Global batches",
    ), modes, 1)
    if all(_is_native_result(row) for row in primary):
        lines.extend([t(
            "每步对整批请求发起一次解码。每轮检查全部请求的验证宽度和接受数，计时结束后逐个核对解码位置。",
            "One decode call processes the entire batch per step. Verification covers every active request's "
            "width and accepted count on every round, and its final decode position after timing.",
        ), ""])
    if any(r["global_batch"] == 8 and r.get("compiled_per_rank_batch") == 2 for r in primary):
        lines.extend([t(
            "GB 8 每卡启用 1 个请求，编译容量为 2，第二个槽位停用。",
            "GB 8 uses one active request per card and leaves the second compiled slot inactive.",
        ), ""])
    if first.get("device_gap"):
        lines.extend([t("### 回放步间隔", "### Replay pacing"), "", t(
            "Device wall 及其换算的吞吐不含步间等待。Host 平均耗时包含提交、校验及等待。",
            "Device wall and rates derived from it exclude inter-step waits. "
            "Mean Host intervals include submission, feedback checks and any waits.",
        ), ""])
        _report_table(lines, t(
            "EP|每卡 B|策略|提交方式|每组步数|等待预算 (ms)|Host 平均 (ms/步)",
            "EP|B/card|Policy|Replay|Burst steps|Pause budget (ms)|Host mean (ms/step)",
        ), [[_ep_label(r), r["per_rank_batch"], r["device_gap"], r["replay_mode"],
             r["gap_burst_steps"] or "—", r["gap_pause_ms"], r["host_step_mean_ms"]] for r in primary], 1)
    if any(_device_metrics(row) for row in primary):
        lines.extend([t("### 转测性能（Device wall）", "### Device performance (Device wall)"), "",
                      t("本表用 Device wall 除以实测接受数得到 TPOT，按未舍入的 TPOT 换算单用户速度、单卡与八卡吞吐。"
                        "下方详细表沿用原始计时源。",
                        "This table divides Device wall by measured acceptance and uses unrounded TPOT for all "
                        "throughputs. The detailed table below retains the original timing source."), ""])
        _report_table(lines, t(
            "EP|每卡 B|平均接受长度|Device wall (ms)|TPOT (ms/token)|单用户 (tok/s)|单卡 (tok/s)|八卡 (tok/s)",
            "EP|B/card|Accepted|Device wall (ms)|TPOT (ms/token)|User (tok/s)|Card (tok/s)|8 cards (tok/s)",
        ), [_device_row(row) for row in primary], 1)
    lines.extend([t("### 单步时延、TPOT 与吞吐", "### Step latency, TPOT and throughput"), ""])
    host_only = any(r.get("timing_source") == "host_wall_ms" for r in primary)
    if host_only:
        lines.extend([t(
            "标记为 host_wall_ms 的行仅有主机计时。该行的主 TPOT 和吞吐按主机耗时计算，设备指标留空。",
            "Rows marked host_wall_ms use host time for primary TPOT and throughput. Device metrics are unavailable for these rows.",
        ), ""])
    show_effective = any(r.get("timing_source") == "effective_us" for r in primary)
    rows, details, latency, ranks = [], [], [], []
    for row in primary:
        case = [_ep_label(row), row.get("per_rank_batch"), row["global_batch"]]
        trace = row.get("strace") or {}
        source = row.get("timing_source")
        device = bool(source and source != "host_wall_ms")
        rows.append([
            *case, _routing_label(row), _report_switch(row.get("eplb")),
            num(row.get("measured_accept_rate"), ".5f"),
            *([num(row.get("slowest_rank_median_ms") if source == "effective_us" else None, ".4f")] if show_effective else []),
            *(num(value, ".4f") for value in _wall_times(row).values()),
            num(row.get("tpot_fastest_ms"), ".4f"),
            num(row.get("tpot_slowest_ms"), ".4f") if device else None,
            num(row.get("per_card_tok_per_s_fastest"), ",.2f"),
        ])
        details.append([
            *case, row.get("per_rank_verify_rows"), row.get("decode_calls_per_step"),
            [row.get("target_routed_panel_bytes"), row.get("draft_routed_panel_bytes")],
            num(row.get("planned_accept_rate"), ".5f"), num(row.get("measured_accept_rate"), ".5f"),
        ])
        skew = row.get("host_launch_skew_median_ms")
        latency.append([
            *case, source, num(row.get("fastest_rank_median_ms")) if device else None,
            num(row.get("slowest_rank_median_ms")) if device else None,
            num(row.get("collective_step_median_ms")) if device else None,
            num(skew if skew is not None else trace.get("host_launch_skew_median_ms")),
        ])
        medians = trace.get("per_rank_median_ms") or {}
        if device and medians:
            values = [medians.get(str(i), medians.get(i)) for i in range(WORLD_SIZE)]
            spread = max(values) - min(values) if None not in values else None
            stats = [trace.get(f"collective_step_{stat}_ms") for stat in ("min", "mean", "max")]
            rounds = trace.get("per_round_collective_ms")
            if None in stats and rounds:
                stats = [min(rounds), sum(rounds) / len(rounds), max(rounds)]
            ranks.append([*case, *map(num, values), num(spread), " / ".join(map(num, stats))])
    wall_headers = "|".join(f"{name} (ms)" for name in _WALL_LABELS)
    if show_effective:
        wall_headers = "Effective (ms)|" + wall_headers
    _report_table(lines, t(
        f"EP|每卡 B|全局 GB|路由|EPLB|实测接受数|{wall_headers}|最快卡 TPOT (ms)|最慢卡 TPOT (ms)|每卡 DPS (tok/s)",
        f"EP|B/card|GB|Routing|EPLB|Measured acceptance|{wall_headers}|Fastest TPOT (ms)|Slowest TPOT (ms)|DPS/card (tok/s)",
    ), rows, 5)
    lines.extend([t("### 解码与验证", "### Decode and verification"), ""])
    _report_table(lines, t(
        "EP|每卡 B|全局 GB|验证行/卡|调用/步|面板字节数（目标 / 草稿）|计划接受数|实测接受数",
        "EP|B/card|GB|Verify rows/card|Calls/step|Panel bytes (target / draft)|Planned acceptance|Measured acceptance",
    ), details, 1)
    lines.extend([t("### 单步时延（ms）", "### Step latency (ms)"), ""])
    _report_table(lines, t("EP|每卡 B|全局 GB|计时来源|最快卡|最慢卡|集体完成|启动偏差",
                           "EP|B/card|GB|Timing source|Fastest|Slowest|Collective|Launch skew"), latency, 4)
    if ranks:
        lines.extend([t("### 各卡单步时延中位数（ms）", "### Median step latency by rank (ms)"), ""])
        _report_table(lines, t("EP|每卡 B|全局 GB|", "EP|B/card|GB|") + "R0|R1|R2|R3|R4|R5|R6|R7|" + t(
            "极差|集体完成最小 / 均值 / 最大", "Spread|Collective min / mean / max",
        ), ranks, 1)
    if baseline:
        by_case = {_row_key(r): r for r in baseline["results"]}
        comparison = []
        for row in primary:
            other = by_case.get(_row_key(row))
            if other is None:
                continue
            if (row.get("device_gap", "off"), row.get("replay_mode")) != (
                    other.get("device_gap", "off"), other.get("replay_mode")):
                # Host and paced Device sweeps use different wall intervals.
                # Keep both result tables and omit a misleading delta row.
                continue
            for field in (
                "timing_source", "context_tokens", "warmup", "rounds", "target_accept_rate", "routing_mode", "eplb",
                "snapshot_requests_per_rank", "lm_head_tp", "synthetic_weights", "zero_engram", "accept_control",
            ):
                if row.get(field) != other.get(field):
                    raise ValueError(f"Cannot compare {_row_key(row)} with different {field}")
            if (row.get("prompt_sha256") and other.get("prompt_sha256")
                    and row["prompt_sha256"] != other["prompt_sha256"]):
                raise ValueError(f"Cannot compare {_row_key(row)} with different source prompts")
            ref = other.get("fastest_rank_median_ms")
            current = row.get("fastest_rank_median_ms")
            delta = current - ref if current is not None and ref is not None else None
            pct = f"{100 * delta / ref:+.2f}%" if ref and delta is not None else None
            comparison.append([
                _ep_label(row), row.get("per_rank_batch"), row["global_batch"], row.get("timing_source"), num(current), num(ref),
                num(delta, "+.3f"), pct, num(row.get("per_card_tok_per_s_fastest"), ",.2f"),
                num(other.get("per_card_tok_per_s_fastest"), ",.2f"),
            ])
        label = _report_cell(baseline.get("label"))
        lines.extend([t("### 同配置对照", "### Matched comparisons"), "",
                      t(f"对照组为 {label}。时延差值为主测减去对照，百分比以对照为分母。",
                        f"Baseline group is {label}. Latency deltas subtract the baseline and percentages use the baseline as denominator."), ""])
        if comparison:
            _report_table(lines, t(
                "EP|每卡 B|全局 GB|计时来源|主测 ms|对照 ms|差值 ms|变化|主测每卡 DPS (tok/s)|对照每卡 DPS (tok/s)",
                "EP|B/card|GB|Source|Primary ms|Baseline ms|Delta ms|Change|Primary DPS/card (tok/s)|Baseline DPS/card (tok/s)",
            ), comparison, 3)
        else:
            lines.extend([t("两组没有相同的 EP 和批量组合。", "No matching EP and batch pairs were recorded."), ""])


def _report_hbm_skips(lines: list[str], perf: dict[str, Any]) -> None:
    t = LOG.text
    rows = []
    for label, group in ((t("主测", "Primary"), perf), (t("对照", "Baseline"), perf.get("comparison") or {})):
        for row in group.get("skipped", []):
            plan = row["hbm_plan"]
            rows.append([
                label, _ep_label(row), _routing_label(row), _report_switch(row.get("eplb")),
                row["per_rank_batch"], row["global_batch"],
                *(fmt_gb(plan[k]) for k in ("weights", "engram", "kv_cache_pools", "rope_state_scratch",
                                           "resident_tensors_total", "ring_heap_reserved", "estimated_total_with_ring")),
                fmt_gb(row["hbm_budget_bytes"]),
            ])
    if rows:
        lines.extend([t("### 因显存预算跳过的配置", "### Cases skipped for HBM capacity"), "", t(
            "按编译后的张量和实际缓存形状计算单卡需求，另计运行堆，未包含通信和驱动开销。以下配置没有性能测量值。",
            "Per-card estimates use compiled tensors, cache geometry and the runtime heap. Communication and driver "
            "overhead are excluded. These cases have no performance measurements.",
        ), ""])
        _report_table(lines, t(
            "分组|EP|路由|EPLB|每卡 B|全局 GB|权重|Engram|KV|其他张量|常驻合计|运行堆|合计|预算",
            "Group|EP|Routing|EPLB|B/card|GB|Weights|Engram|KV|Other tensors|Resident|Heap|Total|Budget",
        ), rows, 4)


def _report_telemetry(lines: list[str], acc: dict[str, Any] | None, rows: list[dict[str, Any]]) -> None:
    t = LOG.text

    def size(value):
        return fmt_gb(value) if value is not None else "—"

    def amount(data):
        elapsed = data.get("elapsed_sec")
        return size(data.get("bytes_per_card")) + " / " + (fmt_duration(elapsed) if elapsed is not None else "—")

    records = []
    for row in ([acc] if acc else []) + rows:
        tel = row.get("telemetry") or {}
        w, engram, kv, hbm = (tel.get(k) or {} for k in ("weights", "engram", "kv_cache", "hbm_per_card_bytes"))
        if not any((w, engram, kv, hbm)):
            continue
        case = t("精度", "Accuracy") if row is acc else f"{_ep_label(row)} · GB {row['global_batch']}"
        crc = kv.get("crc32_verified")
        verified = t("已校验", "Verified") if crc else (t("未校验", "Unchecked") if crc is False else None)
        records.append([
            case, w.get("transfer_mode"), amount(w), _report_num(w.get("agg_gib_per_s"), ".2f"),
            amount(engram), amount(kv), kv.get("mode"), verified, size(hbm.get("resident_tensors_total")),
            size(hbm.get("ring_heap_reserved")),
        ])
    if records:
        lines.extend([t("## 数据加载与单卡 HBM", "## Data loading and HBM per card"), ""])
        _report_table(lines, t(
            "测试|传输方式|权重/耗时|总带宽 GiB/s|Engram/耗时|KV/耗时|KV 模式|CRC32|常驻张量|环形堆",
            "Case|Transfer|Weights/time|Total GiB/s|Engram/time|KV/time|KV mode|CRC32|Resident tensors|Ring heap",
        ), records)


def _report_markdown(payload: dict[str, Any]) -> str:
    t = LOG.text
    acc, perf = payload["accuracy"], payload["performance"]
    rows = (perf or {}).get("primary", [])
    verdict = {
        "PASS": t("通过", "PASS"), "FAIL": t("失败", "FAIL"),
        "ARCHIVED": t("历史缩表记录", "Archived reduced-table run"),
        "SKIPPED": t("全部性能用例因显存预算跳过", "All performance cases skipped for HBM capacity"),
        "COMPLETED": t("性能测量已完成", "Performance completed"), "EMPTY": t("无测量结果", "No measurements"),
    }[payload["overall_status"]]
    lines = [
        "# DeepSeek V4.1 Flash · DSpark " + t("评测报告", "evaluation report"),
        "",
        f"{payload['generated_at_local']} · {payload['generated_at_utc']} UTC",
        "",
        t("## 结果概览", "## Results at a glance"),
        "",
    ]
    reduced = payload.get("engram_scope") == "reduced-16m"
    if reduced:
        lines.extend(["> **" + _legacy_notice() + "**", ""])
    if acc:
        lines.append("- **" + _accuracy_line(acc) + "**")
    else:
        lines.append(f"- **{verdict}**")
    if rows:
        eps = t("、", ", ").join(dict.fromkeys(_ep_label(row) for row in rows))
        lines.append(t(f"- **性能**覆盖 {len(rows)} 组配置，包含{eps}。",
                       f"- **Performance** covers {len(rows)} cases across {eps}."))
    if perf and perf.get("skipped"):
        count = len(perf["skipped"])
        lines.append(t(f"- 另有 {count} 组配置超出单卡显存预算，未计入实测结果。",
                       f"- {count} additional case(s) exceeded the per-card HBM budget and were excluded from measurements."))
    lines.extend(["", t("表格中的破折号表示未记录或不适用。", "A dash indicates an unrecorded or inapplicable value."), ""])
    if acc:
        _report_accuracy(lines, acc)
    if perf:
        _report_performance(lines, perf)
        _report_hbm_skips(lines, perf)
    _report_telemetry(lines, acc, rows)
    lines.extend([t("## 指标口径", "## Metric definitions"), "",
                  t(f"DSpark 每步提议 {DSPARK_SPEC_TOKENS} 个 token，每个请求的验证宽度为 {DECODE_SEQ}。",
                    f"DSpark proposes {DSPARK_SPEC_TOKENS} tokens per step with a verification width of {DECODE_SEQ} per request."), ""])
    if rows:
        lines.extend([
            t("- **接受数**为每个活跃请求每步平均提交的 token 数。只统计正式测量轮次。",
              "- **Acceptance** is the mean number of committed tokens per active request per step over measured rounds."),
            t("- **设备计时**按每卡每轮统计调度耗时，依次选择数据完整的 aicore_wall_us、device_wall_us 或 effective_us。",
              "- **Device time** uses dispatch durations per rank and round. The first complete metric is used in order of aicore_wall_us, device_wall_us and effective_us."),
            t("- **最快卡与最慢卡**分别取各卡单步时延中位数的最小值和最大值。集体完成时延先取每轮各卡最大值，再取各轮中位数。",
              "- **Fastest and slowest** are the minimum and maximum of rank medians. Collective latency is the median of the per-round maxima."),
            t("- **AICore wall** 和 **Device wall** 分别取八卡时延中位数的最小值。前者来自每步 AICore 计时，后者来自设备端的 runner_run.device_wall。两项可能对应不同的卡。",
              "- **AICore wall** and **Device wall** each take the smallest of the eight rank medians. The former uses AICore spans and the latter uses the on-device runner_run.device_wall span. Their fastest ranks can differ."),
            t("- **启动偏差**为各轮首个 chip.run 在不同卡间的最大启动时间差的中位数。",
              "- **Launch skew** is the median gap between the earliest and latest rank starts of chip.run in each round."),
            t("- **TPOT** = 单步时延（ms）÷ 实测接受数。主指标使用最快卡时延，主机回退行使用主机时延。",
              "- **TPOT** = step latency in ms / measured acceptance. The primary metric uses the fastest rank, or host time for host-only rows."),
            t("- **每卡 DPS（tok/s）** = 每卡 B × 1,000 ÷ 主 TPOT（ms）。等效 EP64 同样按 8 张物理卡折算。",
              "- **DPS/card (tok/s)** = batch per card × 1,000 / primary TPOT (ms). Equivalent EP64 also uses eight physical cards."),
            "",
        ])
    _report_environments(lines, payload)
    lines.extend([t("## 报告文件与命令", "## Report files and command"), ""])
    outputs = [
        [t("报告标识", "Report ID"), payload["report_id"]],
        [t("数据格式", "Schema"), payload["schema_version"]],
    ]
    for key, label in (("markdown", "Markdown"), ("json", "JSON"), ("csv", "CSV"), ("terminal_log", t("终端日志", "Terminal log"))):
        if payload["files"].get(key):
            outputs.append([label, payload["files"][key]])
    _report_table(lines, t("项目|内容", "Item|Value"), outputs)
    if payload.get("command_line"):
        lines.extend([t("本次执行命令", "Command used for this report"), "",
                      _report_block(payload["command_line"], "bash"), ""])

    # Only display an actual, verified continuation. Leave the original text untranslated.
    sample = (acc or {}).get("generation_sample") or {}
    if acc and acc.get("passed") and (sample.get("text") or "").strip():
        lines.extend([t("## 模型输出示例", "## Model output sample"), ""])
        mode = sample.get("engram_mode") or acc.get("engram_mode")
        if mode in ENGRAM_MODES:
            mode = f"{mode}  ·  " + t("完整表", "full tables")
        if sample.get("warmup_token_ids"):
            n = len(sample["warmup_token_ids"])
            note = t(f"服务端生成首个 token 和 {n} 个预热 token。其余内容来自 pypto-lib 独立解码。",
                     f"Serving generated the initial token and {n} warmup tokens. The rest comes from standalone pypto-lib decode.")
        elif sample.get("prefill_token_id") is None:
            note = t("片段来自预热后精度回放中实际接受的 token。",
                     "This excerpt decodes accepted tokens from the accuracy replay after warmup.")
        else:
            note = t("首个 token 由预填充生成，其余 token 来自 pypto-lib 独立解码。",
                     "Prefill supplied the first token. The remaining tokens came from standalone pypto-lib decode.")
        lines.extend([note, ""])
        _report_table(lines, t("卡序号|请求序号|接受的 token 数|Engram", "Rank|Request|Accepted tokens|Engram"), [[
            sample.get("rank"), sample.get("request"), len(sample["token_ids"]) if "token_ids" in sample else None, mode,
        ]])
        if sample.get("prompt"):
            prompt = sample["prompt"]
            excerpt = sample.get("prompt_is_excerpt") or len(prompt) > 400
            label = t("提示词末尾", "Prompt tail") if excerpt else t("提示词", "Prompt")
            if sample.get("prompt_kind") == "question" and not excerpt:
                label = t("问题", "Question")
            lines.extend([f"**{label}**", "", _report_block(prompt[-400:]), ""])
        text = sample["text"]
        label = t("模型回答", "Model answer") if sample.get("prompt_kind") == "question" else t("模型续写", "Model continuation")
        if sample.get("stop_reason") != "eos":
            label += t("（片段）", " (excerpt)")
        lines.extend([f"**{label}**", "", _report_block(text[:600])])
    return "\n".join(lines).rstrip() + "\n"


def generate_timestamped_report(
    output_dir: Path,
    *,
    provenance: dict[str, Any],
    accuracy_result: dict[str, Any] | None = None,
    perf_results: list[dict[str, Any]] | None = None,
    compare_perf_results: list[dict[str, Any]] | None = None,
    compare_label: str = "Comparison Baseline",
    command_line: str | None = None,
    timestamp_tag: str | None = None,
    replay: bool = False,
) -> dict[str, str]:
    """Emit timestamped Markdown, JSON, and CSV evaluation reports with stable unambiguous schema."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    now_local = datetime.now().astimezone()
    ts_tag = timestamp_tag or now_local.strftime("%Y%m%d_%H%M%S")
    if (out_dir / f"v41_dspark_eval_report_{ts_tag}.json").exists():
        ts_tag += now_local.strftime("_%f")
    report_id = f"v41_dspark_eval_{ts_tag}"

    perf_sorted = sorted(map(_report_perf_row, perf_results or []), key=_row_key)
    cmp_sorted = sorted(map(_report_perf_row, compare_perf_results or []), key=_row_key)
    _check_sweep(perf_sorted)
    _check_sweep(cmp_sorted)
    if accuracy_result is not None and int(accuracy_result.get("verified_steps", 0)) <= 0:
        raise ValueError("Cannot report an accuracy verdict with no verified steps")

    if accuracy_result is not None and not isinstance(accuracy_result.get("passed"), bool):
        raise ValueError("Accuracy report requires a recorded boolean verdict")
    records = ([accuracy_result] if accuracy_result else []) + perf_sorted + cmp_sorted
    if accuracy_result and accuracy_result.get("snapshot_id"):
        for row in perf_sorted:
            if not row.get("snapshot_id") or row["snapshot_id"] == accuracy_result["snapshot_id"]:
                continue
            _check_ep8_snapshot(row, accuracy_result)
    scopes = {_engram_scope(r) for r in records}
    if "reduced-16m" in scopes and len(scopes) > 1:
        raise ValueError("Cannot combine legacy reduced-table and other Engram measurements.")
    identities = {r["engram_hash_identity"] for r in records if r.get("engram_hash_identity")}
    if len(identities) > 1:
        raise ValueError("Cannot combine measurements with different Engram hash identities.")
    scope = next(iter(scopes)) if len(scopes) == 1 else ("mixed" if scopes else "unknown")
    from scripts.v41_dspark_eval.serving_dump import sample_enabled, sample_line

    if accuracy_result:
        accuracy_result = _accuracy_summary(accuracy_result)
    if accuracy_result and "generation_sample" in accuracy_result:
        sample = accuracy_result["generation_sample"] or {}
        complete = sample.get("stop_reason") == "eos" and sample.get("prompt_kind") == "question"
        if (_engram_scope(accuracy_result) != "full" or not accuracy_result["passed"] or not sample_enabled(sample.get("custom", True))
                or sample.get("source") != "accuracy_accepted_ids" or (not sample.get("token_ids") and sample.get("prefill_token_id") is None)
                or sample_line(sample.get("text", "")) != sample.get("text")
                or not _readable_continuation(sample.get("text", ""), complete_answer=complete)
                or sample_line(sample.get("prompt") or "") != (sample.get("prompt") or "")):
            accuracy_result = {k: v for k, v in accuracy_result.items() if k != "generation_sample"}
    if cmp_sorted and not perf_sorted:
        raise ValueError("A comparison requires primary performance results")
    requested = perf_sorted
    skipped = [r for r in requested if r.get("status") == "skipped_hbm"]
    perf_sorted = [r for r in requested if r.get("status") != "skipped_hbm"]
    baseline_skipped = [r for r in cmp_sorted if r.get("status") == "skipped_hbm"]
    cmp_sorted = [r for r in cmp_sorted if r.get("status") != "skipped_hbm"]
    if accuracy_result is not None and requested:
        overall_status = "PASS" if accuracy_result.get("passed") else "FAIL"
        scope_label = "End-to-End Accuracy + Performance"
    elif accuracy_result is not None:
        overall_status = "PASS" if accuracy_result.get("passed") else "FAIL"
        scope_label = "Accuracy Verification Only"
    elif requested:
        overall_status = "COMPLETED" if perf_sorted else "SKIPPED"
        scope_label = "Performance Sweep Only"
    else:
        overall_status = "EMPTY"
        scope_label = "Environment Snapshot"

    if scope == "reduced-16m":
        overall_status = "ARCHIVED" if overall_status != "FAIL" else "FAIL"
        scope_label = "Historical reduced-table replay"
    md_path = out_dir / f"v41_dspark_eval_report_{ts_tag}.md"
    json_path = out_dir / f"v41_dspark_eval_report_{ts_tag}.json"
    csv_path = out_dir / f"v41_dspark_eval_perf_{ts_tag}.csv"

    paths_out: dict[str, str] = {"markdown": str(md_path), "json": str(json_path)}

    if log_path := os.environ.get("V41_EVAL_LOG_FILE"):
        paths_out["terminal_log"] = log_path

    # Keep machine-readable column names independent of the report language.
    if requested:
        csv_fields = [
            "status", "hbm_budget_bytes", "resident_tensors_total", "ring_heap_reserved", "estimated_total_with_ring",
            "per_rank_batch", "global_batch", "compiled_per_rank_batch", "per_rank_verify_rows",
            "decode_calls_per_step", "verified_requests", "mtp_pool_rows_per_rank",
            "target_routed_panel_bytes", "draft_routed_panel_bytes",
            "ep_mode", "physical_ep", "equivalent_ep", "eplb", "routing_mode", "engram_mode", "lm_head_tp",
            "snapshot_id", "dataset_id", "prompt_sha256", "checkpoint_identity", "snapshot_requests_per_rank",
            "engram_scope", "engram_hash_identity", "zero_engram",
            "context_tokens", "accept_control", "target_accept_rate", "planned_accept_rate", "measured_accept_rate",
            "timing_source", "fastest_rank_median_ms", "slowest_rank_median_ms",
            "collective_step_median_ms", "aicore_wall_median_ms", "device_wall_median_ms",
            "device_tpot_ms", "device_tok_s_user", "device_tok_s_card", "device_tok_s_8cards",
            "host_launch_skew_median_ms",
            "tpot_fastest_ms", "tpot_slowest_ms",
            "per_card_tok_per_s_slowest", "per_card_tok_per_s_fastest",
        ]
        if requested[0].get("device_gap"):
            csv_fields.extend(["device_gap", "replay_mode", "gap_burst_steps", "gap_pause_ms", "host_step_mean_ms"])
        paths_out["csv"] = str(csv_path)

    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "language": LOG.lang,
        "verbosity": "verbose" if LOG.verbose else "compact",
        "report_id": report_id,
        "generated_at_local": now_local.isoformat(timespec="seconds"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": scope_label,
        "engram_scope": scope,
        "overall_status": overall_status,
        "command_line": command_line,
        "environment_scope": "report_generation",
        "environment": provenance,
        "accuracy": accuracy_result,
        "performance": {
            "primary": perf_sorted,
            "skipped": skipped,
            "comparison": {"label": compare_label, "results": cmp_sorted, "skipped": baseline_skipped}
            if cmp_sorted or baseline_skipped else None,
        } if requested else None,
        "files": paths_out,
    }
    if replay:
        _show_saved_results(accuracy_result, perf_sorted, cmp_sorted)
    LOG.detail("REPORT", LOG.text("整理指标口径、测量环境和结果表格。", "Rendering metric definitions, environments and result tables."))
    markdown = _report_markdown(payload)
    if requested:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
            writer.writeheader()
            for row in requested:
                writer.writerow({
                    "status": "measured", **row, **row.get("hbm_plan", {}), **_wall_times(row),
                    "engram_scope": _engram_scope(row),
                })
        LOG.detail("REPORT", LOG.text(f"CSV 已写入 {len(perf_sorted)} 组实测，{len(skipped)} 组跳过。",
                                     f"Saved {len(perf_sorted)} measured and {len(skipped)} skipped cases to CSV."))
    save_json(json_path, payload)
    md_path.write_text(markdown, encoding="utf-8")
    LOG.detail("REPORT", LOG.text("JSON 与 Markdown 已保存。", "JSON and Markdown saved."))
    show_summary(payload)
    return paths_out


# ---------------------------------------------------------------------------
# Built-In CPU Self-Test Suite (Zero NPU Required)
# ---------------------------------------------------------------------------

def _test_full_engram(model_dir: Path) -> None:
    """Check both placements against the checkpoint's native NgramHashState."""
    from unittest import TestCase

    check = TestCase()
    tables = [build_engram_hash_tables(model_dir, mode=mode) for mode in ENGRAM_MODES]
    identity = engram_hash_identity(tables[0])
    tokens = torch.tensor([10, 200, 3456, 78901, 129000, 5, 42, 9999], dtype=torch.int64)
    # Reference generated with inference/engram.py, prefix [99, 88, 77],
    # start_pos=3, transposed to [layer, token, column] as little-endian int32.
    expected = "2d6500d11820d0abff22ab3a9ca23947f920ba37ad6597fe3d945f7cb07933e1"
    for table in tables:
        assert engram_hash_identity(table) == identity
        assert table.shard_rows == (ENGRAM_TABLE_ROWS + WORLD_SIZE - 1) // WORLD_SIZE == 48_002_086
        assert table.table_rows == table.shard_rows * WORLD_SIZE
        assert tuple(table.primes.sum(1).tolist()) == ENGRAM_LAYER_ROWS
        assert table.primes[:, 0].tolist() == [16_000_057, 16_000_477]
        assert table.primes.unique().numel() == 2 * ENGRAM_HASH_COLS
        assert torch.all(table.offsets[:, 0] == 0)
        assert torch.equal(table.offsets[:, 1:], table.primes.cumsum(1)[:, :-1].int())
        ids = compute_engram_hashes_cpu(tokens, table, history_newest_first=[77, 88, 99])
        assert hashlib.sha256(ids.numpy().astype("<i4").tobytes()).hexdigest() == expected
        assert torch.all(ids >= table.offsets[:, None, :])
        assert torch.all(ids < (table.offsets + table.primes)[:, None, :])
        assert (ids // table.shard_rows).unique().tolist() == list(range(WORLD_SIZE))
        LOG.detail("ENGRAM", f"{table.mode}  ·  {ids.numel()} " + LOG.text(
            "个查表 ID 与 checkpoint 参考实现一致，覆盖全部 8 个分片。",
            "lookup IDs matched the checkpoint reference across all eight shards.",
        ))
    meta = tables[0].as_dict()
    manifest = {"pool_geometry": {"engram_mode": "device-full"}, "engram_hash_identity": identity,
                "dump_config": {"engram_hash_identity": identity}}
    assert check_snapshot_engram(manifest, meta, tables[1]) == identity
    assert check_snapshot_engram({"pool_geometry": {"engram_mode": "host-full"}}, meta, tables[1]) == identity
    with check.assertRaises(ValueError):
        snapshot_engram_mode({"pool_geometry": {"engram_mode": "deepinfer"}})
    with check.assertRaises(ValueError):
        check_snapshot_engram(dict(manifest, engram_hash_identity="changed"), meta, tables[1])
    for name, tensor in meta.items():
        corrupted = tensor.clone()
        corrupted.flatten()[0] += 1
        with check.assertRaises(ValueError):
            check_snapshot_engram(manifest, {**meta, name: corrupted}, tables[1])
    with check.assertRaises(ValueError):
        build_engram_hash_tables(model_dir, mode="device-full", table_rows=16_000_000)


def run_cpu_self_tests(*, model_dir: Path, workdir: Path, serving_dir: Path | None) -> None:
    """Verify AST signature contract, batch overrides, EPLB, accept-rate, Engram, KV expansion, host_orch_opt, and reporting."""
    t = LOG.text
    LOG.banner(t("CPU 自检  ·  无需占卡", "CPU self-tests  ·  no device required"))
    lib_root = repo_root()

    # 1) AST SignatureContractValid check on entries.py (latest PyPTO ParamDirectionOrder 1005 & ReturnWritableContract 1006).
    from scripts.v41_dspark_eval.runtime import _entry_source

    entries_src = _entry_source(uniform_counts=True).decode()
    if os.getenv("V41_EVAL_VERSION_MODE") == "latest":
        if "NATIVE_ARRAYS = True" in entries_src:
            assert "DECODE_BATCH, DSPARK_QUERY_WIDTH, D]" in entries_src
        else:
            assert entries_src.count("DECODE_BATCH, DRAFT_DSPARK_QUERY_WIDTH, D]") == 2
        assert "draft_head_hidden.bind_dynamic" not in entries_src
    tree = ast.parse(entries_src)
    checked_fns = 0
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("l2_decode_fwd_dspark_eval", "l3_decode_fwd_dspark_eval"):
            checked_fns += 1
            # The tracked array HOST entry has implicit None and no return
            # statement. The CHIP entry still requires an explicit annotation.
            if node.name.startswith("l3_") and "NATIVE_ARRAYS = True" in entries_src and node.returns is None:
                assert not any(isinstance(x, ast.Return) for x in ast.walk(node))
            else:
                assert node.returns is not None and ast.unparse(node.returns) == "None", (
                    f"{node.name} must annotate -> None for ReturnWritableContract (1006)"
                )
            order_rank = {"In": 0, "InOut": 1, "Out": 2}
            max_seen = 0
            for arg in node.args.args:
                if arg.annotation is None:
                    continue
                ann = ast.unparse(arg.annotation)
                direction = None
                if ann.startswith("pl.InOut[") or ann.startswith("pld.InOut["):
                    direction = "InOut"
                elif ann.startswith("pl.Out[") or ann.startswith("pld.Out["):
                    direction = "Out"
                elif ann.startswith("pl.Tensor[") or ann.startswith("pld.Tensor[") or ann.startswith("pl.In[") or ann.startswith("pld.In["):
                    direction = "In"
                if direction is not None:
                    rank = order_rank[direction]
                    assert rank >= max_seen, (
                        f"{node.name} parameter {arg.arg} ({direction}) violates strict In -> InOut -> Out order!"
                    )
                    max_seen = rank
    assert checked_fns == 2
    LOG.info("SELFTEST", LOG.text("[通过 1/15] 入口签名与参数方向", "[PASS 1/15] entries.py strict In -> InOut -> Out & -> None contract (latest PyPTO 1005/1006)"))

    # 2) Decode capacity per physical card and entry ABI selection.
    cases = [
        (8, False, False, 8, "l3_decode_fwd_dspark", 384, 48, 128, 16),
        (64, True, True, 8, "l3_decode_fwd_dspark_eval", 48, 7, 16, 3),
        (64, True, False, 16, "l3_decode_fwd_dspark_eval", 48, 7, 16, 3),
        (64, False, True, 32, "l3_decode_fwd_dspark_eval", 48, 6, 16, 2),
        (64, True, True, 64, "l3_decode_fwd_dspark_eval", 48, 7, 16, 3),
        (64, True, True, 128, "l3_decode_fwd_dspark_eval", 48, 7, 16, 3),
        (64, True, True, 256, "l3_decode_fwd_dspark_eval", 48, 7, 16, 3),
        (64, True, True, 512, "l3_decode_fwd_dspark_eval", 48, 7, 16, 3),
        (64, True, True, 1024, "l3_decode_fwd_dspark_eval", 48, 7, 16, 3),
        (64, True, True, 2048, "l3_decode_fwd_dspark_eval", 48, 7, 16, 3),
        (8, True, True, 512, "l3_decode_fwd_dspark_eval", 384, 49, 128, 17),
        (8, True, True, 1024, "l3_decode_fwd_dspark_eval", 384, 49, 128, 17),
        (8, True, True, 2048, "l3_decode_fwd_dspark_eval", 384, 49, 128, 17),
        (16, True, True, 512, "l3_decode_fwd_dspark_eval", 192, 25, 64, 9),
        (32, True, True, 512, "l3_decode_fwd_dspark_eval", 96, 13, 32, 5),
    ]
    LOG.detail("SELFTEST", t(f"逐项检查 {len(cases)} 种入口与形状组合", f"Checking {len(cases)} entry and shape combinations"))
    for case_no, (ep_mode, eplb, acc, gb, expected_entry, t_log, t_loc, d_log, d_loc) in enumerate(cases, 1):
        cfg = EvalCaseConfig(
            ep_mode=ep_mode, eplb=eplb, global_batch=gb, accept_control=acc,
            routing_mode="balanced" if ep_mode == 64 and acc else "real",
        )
        code = (
            "import sys, json; "
            f"sys.argv = {cfg.build_model_argv()!r}; "
            f"sys.path.insert(0, {str(_REPO_ROOT)!r}); "
            f"sys.path.insert(0, {str(lib_root / 'models/deepseek_v4_1_flash')!r}); "
            "from scripts.v41_dspark_eval.data_io import bootstrap_python_paths; bootstrap_python_paths(); "
            "from scripts.v41_dspark_eval.runtime import _compile_entries; "
            "import pathlib, tempfile; tmp = tempfile.TemporaryDirectory(); "
            f"m = _compile_entries(pathlib.Path(tmp.name), uniform_counts={eplb or acc!r}); "
            "e = m.select_dspark_entry(); "
            "print(json.dumps({"
            "'entry': e.__name__, 'batch': m.DECODE_BATCH, 'pool_rows': m.POOL_ROWS, 't_log': m.TARGET_FWD_N_EXPERTS, "
            "'t_loc': m.TARGET_FWD_N_LOCAL_EXPERTS, 'd_log': m.DRAFT_N_EXPERTS, "
            "'d_loc': m.DRAFT_N_LOCAL_EXPERTS, 'eplb_flag': m.EPLB_ENABLED, 'acc_flag': m.ACCEPT_CONTROL_ENABLED"
            "}))"
        )
        out = subprocess.check_output([sys.executable, "-c", code], text=True).strip().splitlines()[-1]
        info = json.loads(out)
        assert info["entry"] == expected_entry, info
        assert info["batch"] == cfg.compiled_per_rank_batch, info
        assert info["pool_rows"] == max(MIN_MTP_SLOTS, cfg.compiled_per_rank_batch + 1) * DSPARK_SPEC_TOKENS, info
        assert (info["t_log"], info["t_loc"], info["d_log"], info["d_loc"]) == (t_log, t_loc, d_log, d_loc), info
        assert info["eplb_flag"] == eplb and info["acc_flag"] == acc, info
        LOG.detail("SELFTEST", f"{case_no:02d}/{len(cases)}  ·  {_ep_label({'ep_mode': ep_mode})}  ·  B{gb // WORLD_SIZE} · GB{gb}"
                   + f"  ·  EPLB {_report_switch(eplb)}  ·  {info['entry']}  ✓")
    LOG.info("SELFTEST", LOG.text("[通过 2/15] 批量覆盖与入口选择", "[PASS 2/15] Native batch capacity, MTP extent and entry selection up to 256 requests/card"))

    # 3) EPLB placement & routing invariants.
    hot = [[37, 12, 41, 3, 29, 0, 47, 19] for _ in range(4)]
    l2p, rc, p2l = build_eplb_placement(48, 8, 7, max_replicas=8, bank_layers=4, hot_experts_per_layer=hot)
    assert l2p.shape == (4 * 48, 8) and rc.shape == (4 * 48,) and p2l.shape == (4, 8, 7)
    for layer in range(4):
        assert int(rc[layer * 48 : (layer + 1) * 48].sum().item()) == 56
        seen_phys: set[int] = set()
        for e in range(48):
            cnt = int(rc[layer * 48 + e].item())
            assert cnt == (2 if e in hot[layer] else 1)
            for idx in range(cnt):
                ps = int(l2p[layer * 48 + e, idx].item())
                assert 0 <= ps < 56 and ps not in seen_phys
                seen_phys.add(ps)
                assert int(p2l[layer, ps // 7, ps % 7].item()) == e
        assert len(seen_phys) == 56

    logical_ids = torch.randint(0, 48, (64, 6), dtype=torch.int32)
    mapped_real = golden_eplb_map_routes(
        logical_ids, l2p, rc, num_tokens=64, rank=3, layer_id=2,
        n_logical=48, n_ranks=8, local_experts=7, bank_layers=4, balanced=False,
    )
    for row in range(64):
        for lane in range(6):
            ps = int(mapped_real[row, lane].item())
            assert int(p2l[2, ps // 7, ps % 7].item()) == int(logical_ids[row, lane].item())

    # B16 stresses both banks: 64 target rows and 48 draft rows per rank.
    for logical, slots, topk, width in ((48, 7, 6, DECODE_SEQ), (16, 3, 3, DSPARK_SPEC_TOKENS)):
        num_tokens = 16 * width
        l2p, rc, _ = build_eplb_placement(logical, WORLD_SIZE, slots, max_replicas=8, bank_layers=4)
        ids = torch.arange(num_tokens * topk, dtype=torch.int32).reshape(num_tokens, topk) % logical
        counts = torch.zeros(WORLD_SIZE * slots, dtype=torch.int64)
        for rank in range(WORLD_SIZE):
            mapped = golden_eplb_map_routes(
                ids, l2p, rc, num_tokens=num_tokens, rank=rank, layer_id=2,
                n_logical=logical, n_ranks=WORLD_SIZE, local_experts=slots, bank_layers=4, balanced=True,
            )
            counts += torch.bincount(mapped.flatten(), minlength=counts.numel())
        assert counts.min().item() > 0 and (counts.max().item() - counts.min().item()) <= 1
        assert (counts.view(WORLD_SIZE, slots).sum(1) == num_tokens * topk).all()
    LOG.info("SELFTEST", LOG.text("[通过 3/15] EPLB 专家分配与路由", "[PASS 3/15] EPLB placement & real/balanced routing invariants (56/24 physical slots)"))

    # 4) Exact acceptance across the six per-card workloads.
    for rb in DEFAULT_PER_RANK_BATCHES:
        plan = make_accept_plan(15, WORLD_SIZE, rb)
        assert plan.shape == (15, WORLD_SIZE, rb)
        assert set(plan.unique().tolist()) == {3, 4}
        assert abs(float(plan.float().mean().item()) - 3.5) < 1e-9
        for step in range(15):
            assert abs(float(plan[step].float().mean().item()) - 3.5) < 1e-9
    LOG.info("SELFTEST", LOG.text("[通过 4/15] 每卡 8 至 256 条请求，每步平均接受 3.5 个 token",
                                  "[PASS 4/15] Exactly 3.5 accepted tokens per request per step across 8 to 256 requests per card"))

    # 5) Full checkpoint layout, exact hash IDs and per-shard upload.
    from scripts.v41_dspark_eval.data_io import _test_engram_upload

    _test_engram_upload()
    if (model_dir / "tokenizer.json").is_file():
        _test_full_engram(model_dir)
        LOG.info("SELFTEST", t("[通过 5/15] 完整 Engram：48 列查表、八卡分片、尾部补齐与快照校验",
                               "[PASS 5/15] Full Engram hash IDs, eight-way placement, padding and snapshot checks"))
    else:
        LOG.info("SELFTEST", t("[跳过 5/15] 已校验模拟上传，缺少分词器，无法核对查表 ID",
                               "[SKIP 5/15] Upload fixture passed. Missing tokenizer for reference hash IDs") + f"  {model_dir}")

    # 6) LZ4+CRC32 snapshot round-trip & zero-aliasing batch expansion.
    with tempfile.TemporaryDirectory(prefix="v41-snap-unit-") as tmp:
        p = Path(tmp) / "test_tensor"
        src = torch.randint(0, 255, (8, 16, 128), dtype=torch.uint8)
        layout = save_tensor_lz4(p, src)
        for r in range(8):
            assert torch.equal(load_rank_shard_to_cpu(p, layout, r), src[r])

    B_srv = 16
    host_meta = {
        "slot_ids": torch.full((8, B_srv), -1, dtype=torch.int32),
        "generations": torch.zeros((8, B_srv), dtype=torch.int32),
        "target_window_table": torch.zeros((8, B_srv, 3), dtype=torch.int32),
        "target_c2a_table": torch.zeros((8, B_srv, 1025), dtype=torch.int32),
        "target_c1a_table": torch.zeros((8, B_srv, 1025), dtype=torch.int32),
        "state_block_table": torch.zeros((8, B_srv, 1), dtype=torch.int32),
        "draft_table": torch.zeros((8, 3, B_srv, 3), dtype=torch.int32),
        "sampling_temperatures": torch.full((8, B_srv), 0.3, dtype=torch.float32),
        "sampling_top_ps": torch.full((8, B_srv), 0.95, dtype=torch.float32),
        "sampling_seeds": torch.arange(B_srv, dtype=torch.int64).unsqueeze(0).repeat(8, 1),
    }
    host_meta["slot_ids"][:, 0] = 0
    host_meta["generations"][:, 0] = 1
    host_meta["target_window_table"][:, 0] = torch.arange(3, dtype=torch.int32)
    host_meta["target_c2a_table"][:, 0] = torch.arange(1025, dtype=torch.int32)
    host_meta["target_c1a_table"][:, 0] = torch.arange(1025, dtype=torch.int32)
    host_meta["draft_table"][:, :, 0] = torch.arange(3, dtype=torch.int32)

    dspark_state = {
        "state_tokens": torch.full((8, B_srv, 4), 123, dtype=torch.int64),
        "state_meta": torch.zeros((8, B_srv, 16), dtype=torch.int32),
        "mtp_token_ids_pool": torch.full((8, 195), 129279, dtype=torch.int32),
        "mtp_confidence_pool": torch.ones((8, 195), dtype=torch.float32),
        "mtp_logprobs_index_pool": torch.zeros((8, 195, 1024), dtype=torch.int32),
        "mtp_logprobs_pool": torch.zeros((8, 195, 1024), dtype=torch.float32),
    }
    dspark_state["state_meta"][:, 0, STATE_VALID] = 1
    dspark_state["state_meta"][:, 0, STATE_GENERATION] = 1
    dspark_state["state_meta"][:, 0, STATE_ANCHOR] = 131072
    dspark_state["state_meta"][:, 0, STATE_COMMITTED] = 131072
    dspark_state["state_meta"][:, 0, STATE_DRAFT_COUNT] = 3
    dspark_state["state_meta"][:, 0, STATE_LIMIT] = 131200
    dspark_state["mtp_token_ids_pool"][:, 3:6] = torch.tensor([55, 66, 77], dtype=torch.int32)

    manifest = {"pool_geometry": {"max_seq_len": 131200}}
    for rb in (1, 2, 4, *DEFAULT_PER_RANK_BATCHES):
        cb = max(2, rb)
        exp = build_expanded_batch_plan(
            manifest, dspark_state, host_meta,
            target_per_rank_batch=rb, compiled_per_rank_batch=cb, extra_decode_steps=20,
        )
        assert exp.target_window_table[0, :rb].unique().numel() == rb * exp.req_window_pages
        assert exp.target_c2a_table[0, :rb].unique().numel() == rb * exp.req_c2a_pages
        assert exp.target_c1a_table[0, :rb].unique().numel() == rb * exp.req_c1a_pages
        assert exp.state_block_table[0, :rb].unique().numel() == rb
        assert exp.draft_table[0, 0, :rb].unique().numel() == rb * exp.req_draft_pages
        pool_rows = max(MIN_MTP_SLOTS, cb + 1) * DSPARK_SPEC_TOKENS
        for name in ("mtp_token_ids_pool", "mtp_confidence_pool", "mtp_logprobs_index_pool", "mtp_logprobs_pool"):
            pool = getattr(exp, name)
            assert pool.shape[1] == pool_rows
            assert torch.equal(pool[:, :3], dspark_state[name][:, :3])
            assert torch.equal(pool[:, rb * 3:rb * 3 + 3], dspark_state[name][:, 3:6])
        if rb < cb:
            assert bool((exp.slot_ids[:, rb:] == -1).all())
            assert bool((exp.state_meta[:, rb:, STATE_VALID] == 0).all())
    from scripts.v41_dspark_eval.data_io import _test_kv_page_copy

    _test_kv_page_copy()
    LOG.info("SELFTEST", LOG.text("[通过 6/15] KV 压缩、校验和每卡 256 个独立请求槽位",
                                  "[PASS 6/15] LZ4+CRC32 and 256 independent request slots per card"))

    # 7) lm_head_project TP=1 barrier guard.
    lm_src = (lib_root / "models/deepseek_v4_1_flash/lm_head.py").read_text(encoding="utf-8")
    body = lm_src.split("def lm_head_project(", 1)[1].split("def lm_head(", 1)[0]
    assert "pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)" in body
    assert "pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)" in body
    LOG.info("SELFTEST", LOG.text("[通过 7/15] LM-head 同步检查", "[PASS 7/15] lm_head_project (TP=1) drains AIC/AIV PIPE_ALL before exit"))

    # 8) host_orch_opt AST rewrite, equivalence, DFX marking, and backup/restore.
    sample_src = '''\
import torch
from simpler.task_interface import CallConfig, CommBufferSpec, DataType, TaskArgs, TensorArgType
from pypto.runtime.tensor_arg import make_tensor_arg, check_window_capacity
from pypto.runtime.distributed_runner import add_chip_tensor_arg, _submit_chip
from pypto.runtime.distributed_runner import prepare_rank_column

def _alloc_intermediates(tensors, world_size=1):
    tensors["__comm_d0_ord"] = [torch.zeros((1,), dtype=torch.int32) for _ in range(max(world_size, 1))]

def l3_sample_decode(orch, _args, config, *, tensors, callables, sub_ids, _keep, world_size, _domain_provider=None, _window_sources=None):
    VOCAB_DYN = tensors["emb__ssa_v0"].shape[1]
    BLOCKS_DYN = tensors["kv_pool__ssa_v0"].shape[1]
    with (_domain_provider or orch.allocate_domain)(name="comm_d0") as __comm_d0:
        t__tmp_v0 = world_size
        for rank__idx_v0 in range(0, t__tmp_v0, 1):
            tensors["t__tmp_v1"] = tensors["slot_ids__ssa_v0"][rank__idx_v0, 0:8]
            tensors["t__tmp_v2"] = tensors["emb__ssa_v0"][rank__idx_v0, 0:VOCAB_DYN, 0:4]
            tensors["t__tmp_v3"] = tensors["kv_pool__ssa_v0"][rank__idx_v0, 0:BLOCKS_DYN, 0:2]
            _ta_0 = TaskArgs()
            add_chip_tensor_arg(_ta_0, orch._worker, tensors["t__tmp_v1"], TensorArgType.INPUT, callables, "l2_sample", 0)
            add_chip_tensor_arg(_ta_0, orch._worker, tensors["engram_map__ssa_v0"], TensorArgType.INPUT, callables, "l2_sample", 1)
            add_chip_tensor_arg(_ta_0, orch._worker, tensors["t__tmp_v2"], TensorArgType.INPUT, callables, "l2_sample", 2)
            add_chip_tensor_arg(_ta_0, orch._worker, tensors["moe_num_tokens__ssa_v0"], TensorArgType.INPUT, callables, "l2_sample", 3)
            add_chip_tensor_arg(_ta_0, orch._worker, tensors["t__tmp_v3"], TensorArgType.INOUT, callables, "l2_sample", 4)
            _ta_0.add_tensor(make_tensor_arg(orch._worker, tensors["__comm_d0_ord"][rank__idx_v0]), TensorArgType.INOUT)
            _ta_0.add_scalar(rank__idx_v0)
            _keep.append(_ta_0)
            _submit_chip(orch, callables["l2_sample"], _ta_0, config, rank__idx_v0)

l3_sample_decode._pypto_distributed_entry = True
'''
    opt_src, stats = optimize_host_orch_source(sample_src)
    assert OPT_MARKER in opt_src and stats["loops_rewritten"] == 1 and stats["hoisted_rank_columns"] == 3
    opt_src2, stats2 = optimize_host_orch_source(opt_src)
    assert opt_src2 == opt_src and stats2["already_optimized"] is True

    with tempfile.TemporaryDirectory(prefix="v41-ho-opt-") as tmp:
        compiled_tmp = Path(tmp) / "compiled"
        orch_dir = compiled_tmp / "orchestration"
        orch_dir.mkdir(parents=True)
        ho_path = orch_dir / "host_orch.py"
        ho_path.write_text(sample_src, encoding="utf-8")
        meta_obj = {
            "schema": 4,
            "supported_execution_modes": ["program"],
            "params": [
                {"name": "slot_ids__ssa_v0", "direction": "In", "shape": [8, 8], "dtype": "int32", "layout": "ND"},
                {"name": "ext_win", "direction": "In", "shape": [8], "dtype": "uint8", "layout": "ND", "is_distributed": True},
            ],
            "num_return_types": 0,
            "platform": "a5",
            "backend_type": "Ascend950",
            "distributed_config": {"device_ids": [0, 1], "num_sub_workers": 0, "runtime": "host_build_graph", "aicpu_thread_num": 0},
            "entry_digest": "stale",
        }
        (compiled_tmp / "distributed_meta.json").write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
        f_stats = optimize_host_orch_file(ho_path)
        assert f_stats["entry_digest_synced"] is True
        assert restore_host_orch_file(ho_path) is True and ho_path.read_text(encoding="utf-8") == sample_src

    class _FakeTaskArgs:
        def __init__(self) -> None:
            self.tensors: list[tuple[torch.Tensor, str]] = []
            self.scalars: list[int] = []

        def add_tensor(self, t: Any, tag: str) -> None:
            self.tensors.append((t, tag))

        def add_scalar(self, v: int) -> None:
            self.scalars.append(int(v))

    class _FakeOrch:
        def __init__(self) -> None:
            self._worker = object()
            self.single_submits: list[tuple[Any, _FakeTaskArgs, int]] = []
            self.group_submits: list[tuple[Any, list[_FakeTaskArgs], list[int]]] = []
            self._dfx_chip_names: dict[int, str] = {}

        def allocate_domain(self, **_kw: Any) -> Any:
            return nullcontext(None)

        def submit_next_level(self, cid: Any, ta: _FakeTaskArgs, _cfg: Any, *, worker: int) -> str:
            self.single_submits.append((cid, ta, worker))
            return f"single:{worker}"

        def submit_next_level_group(self, cid: Any, tas: list[_FakeTaskArgs], _cfg: Any, *, workers: list[int]) -> str:
            self.group_submits.append((cid, tas, list(workers)))
            return "group"

    def _exec_ho(code: str, tensors_in: dict[str, Any]) -> _FakeOrch:
        # The legacy emitter is still tested after newer PyPTO versions
        # dropped these private helpers. The fake worker below supplies them.
        tree = ast.parse(code)
        tree.body = [n for n in tree.body if not (
            isinstance(n, ast.ImportFrom) and n.module == "pypto.runtime.distributed_runner"
        )]
        ns: dict[str, Any] = {}
        exec(compile(tree, "<test_ho>", "exec"), ns)
        ns["TaskArgs"] = _FakeTaskArgs
        ns["TensorArgType"] = SimpleNamespace(INPUT="IN", INOUT="INOUT", OUTPUT_EXISTING="OUT")
        ns["prepare_rank_column"] = lambda _c, _w, _k, src, shp: (src.unbind(0), src.unbind(0)) if isinstance(src, torch.Tensor) and tuple(src.shape) == shp else None
        ns["make_tensor_arg"] = lambda _w, t: t
        ns["add_chip_tensor_arg"] = lambda ta, _w, t, tag, _c, _n, _i: ta.add_tensor(t, tag)
        ns["_submit_chip"] = lambda orch, cid, ta, cfg, w: orch.submit_next_level(cid, ta, cfg, worker=w)
        ns["_eval_resolve_chip_worker"] = lambda _o, w: int(w)
        ns["_eval_dfx_rank_label"] = lambda w: f"rank{w}"
        orch = _FakeOrch()
        cid = object()
        orch._dfx_chip_names[id(cid)] = "l2_sample"
        tensors = dict(tensors_in)
        ns["_alloc_intermediates"](tensors, world_size=8)
        ns["l3_sample_decode"](orch, None, SimpleNamespace(output_prefix=""), tensors=tensors, callables={"l2_sample": cid}, sub_ids={}, _keep=[], world_size=8)
        return orch

    base_t = {
        "slot_ids__ssa_v0": torch.arange(8 * 8, dtype=torch.int32).reshape(8, 8),
        "emb__ssa_v0": torch.arange(8 * 5 * 4, dtype=torch.int32).reshape(8, 5, 4),
        "kv_pool__ssa_v0": torch.arange(8 * 3 * 2, dtype=torch.int32).reshape(8, 3, 2),
        "engram_map__ssa_v0": torch.arange(16, dtype=torch.int32),
        "moe_num_tokens__ssa_v0": torch.tensor([32], dtype=torch.int32),
    }
    o_orig, o_opt = _exec_ho(sample_src, base_t), _exec_ho(opt_src, base_t)
    assert len(o_orig.single_submits) == 8 and len(o_opt.group_submits) == 1
    for r in range(8):
        for (t0, tag0), (t1, tag1) in zip(o_orig.single_submits[r][1].tensors, o_opt.group_submits[0][1][r].tensors, strict=True):
            assert tag0 == tag1 and torch.equal(t0, t1)
    LOG.info("SELFTEST", LOG.text("[通过 8/15] 主机调度优化等价性", "[PASS 8/15] host_orch_opt AST rewrite, digest sync, backup/restore, and group-submit equivalence"))

    # 9) Timestamped report generator smoke test.
    with tempfile.TemporaryDirectory(prefix="v41-report-unit-") as tmp:
        prov = collect_environment_provenance(model_dir=model_dir, workdir=workdir, serving_dir=serving_dir)
        mock_acc = {
            "passed": True,
            "snapshot_dir": "/tmp/mock_snap",
            "prompt_tokens": 131072,
            "dump_seq_lens": [131078] * 8,
            "lm_head_tp": 8,
            "engram_mode": DEFAULT_ENGRAM_MODE,
            "verified_steps": 2,
            "exact_match_steps": 2,
            "elapsed_sec": 12.3,
            "step0_hidden_metrics": {"target_hidden_padded": {"max_abs_err": 0.0, "mean_abs_err": 0.0, "cosine_sim": 1.0}},
            "steps": [
                {"step": 0, "passed": True, "active_widths_exact": True, "accepted_counts_exact": True,
                 "accepted_ids_exact": True, "last_sampled_exact": True, "draft_ids_exact": True,
                 "committed_exact": True, "confidences_max_abs_err": 0.0, "mean_accepted_tokens": 3.5},
            ],
        }
        mock_perf = [{
            "global_batch": 64, "per_rank_batch": 8, "per_rank_verify_rows": 32,
            "ep_mode": 64, "eplb": True, "routing_mode": "real", "engram_mode": DEFAULT_ENGRAM_MODE,
            "lm_head_tp": 1, "context_tokens": 131072, "kv_source": "/tmp/mock_snap",
            "accept_control": True, "target_accept_rate": 3.5, "planned_accept_rate": 3.5, "measured_accept_rate": 3.5,
            "timing_source": "aicore_wall_us", "fastest_rank_median_ms": 20.0,
            "slowest_rank_median_ms": 20.5, "collective_step_median_ms": 20.6,
            "host_wall_median_ms": 21.0, "host_launch_skew_median_ms": 0.14,
            "tpot_fastest_ms": 5.7143, "tpot_slowest_ms": 5.8571,
            "per_card_tok_per_s_slowest": 1365.85, "global_tok_per_s_slowest": 10926.83,
            "warmup": 3, "rounds": 10,
            "strace": {
                "per_rank_dispatches_per_round": {str(r): [1] * 10 for r in range(WORLD_SIZE)},
                "device_wall_per_rank_median_ms": {str(r): 20.6 + r / 100 for r in range(WORLD_SIZE)},
            },
        }]
        from unittest.mock import patch

        from unittest import TestCase

        check = TestCase()
        measured = mock_perf[0]
        device_times = measured["strace"]["device_wall_per_rank_median_ms"]
        check.assertEqual(tuple(_wall_times(measured).values()), (20.5, max(device_times.values())))
        device = _device_metrics(measured)
        assert device["device_tpot_ms"] == round(20.67 / 3.5, 4)
        assert device["device_tok_s_8cards"] == round(3500 * measured["per_rank_batch"] * WORLD_SIZE / 20.67, 2)
        aggregate = {"ep_mode": 64, "global_tok_per_s_slowest": 800.0, "global_tok_per_s_fastest": 880.0}
        projected = _report_perf_row(aggregate)
        assert projected == {"ep_mode": 64, "per_card_tok_per_s_slowest": 100.0, "per_card_tok_per_s_fastest": 110.0}
        assert _report_perf_row(projected) == projected and aggregate["global_tok_per_s_slowest"] == 800.0
        for partial in (None, {}, {"1": 20.9}, {**device_times, "0": 0}, {**device_times, "1": float("nan")}):
            incomplete = dict(measured, strace={"device_wall_per_rank_median_ms": partial})
            check.assertEqual(tuple(_wall_times(incomplete).values()), (20.5, None))
            assert not _device_metrics(incomplete)
        fallback = dict(measured, timing_source="device_wall_us", strace={})
        check.assertEqual(tuple(_wall_times(fallback).values()), (None, 20.5))
        for source in ("effective_us", "host_wall_ms", None):
            check.assertEqual(tuple(_wall_times(dict(measured, timing_source=source)).values()), (None, None))
        check.assertEqual(tuple(_wall_times({}).values()), (None, None))
        reduced = dict(mock_acc, engram_mode="deepinfer")
        with check.assertRaisesRegex(ValueError, "reduced-table"):
            generate_timestamped_report(tmp, provenance=prov, accuracy_result=reduced, perf_results=mock_perf)
        with check.assertRaisesRegex(ValueError, "hash identities"):
            generate_timestamped_report(tmp, provenance=prov, accuracy_result=dict(mock_acc, engram_hash_identity="A"),
                                        perf_results=[dict(mock_perf[0], engram_hash_identity="B")])
        # Retain an EPLB-off EP64 fixture for historical replay and mixed-profile checks.
        matrix = [dict(mock_perf[0], ep_mode=ep, global_batch=batch * WORLD_SIZE, per_rank_batch=batch,
                       compiled_per_rank_batch=batch, per_rank_verify_rows=batch * DECODE_SEQ,
                       measured_active_width=4, mtp_pool_rows_per_rank=max(65, batch + 1) * 3,
                       routing_mode="balanced" if ep == 64 else "real", eplb=ep != 64,
                       snapshot_requests_per_rank=EP8_SOURCE_REQUESTS if ep == WORLD_SIZE else 1,
                       snapshot_id="native" if ep == WORLD_SIZE else "shared",
                       kv_source="/tmp/native" if ep == WORLD_SIZE else "/tmp/mock_snap",
                       input_identity="native-input" if ep == WORLD_SIZE else "shared-input",
                       environment_identity="tools", checkpoint_identity="weights", model_source_identity="model",
                       batch_unit="per_card", decode_calls_per_step=1, verified_requests=batch * WORLD_SIZE)
                  for ep in SUPPORTED_EP_MODES for batch in DEFAULT_PER_RANK_BATCHES]
        acc = dict(mock_acc, snapshot_id="shared", requests_per_rank=1, checkpoint_identity="weights",
                   model_source_identity="model", routing_mode="real", ep_mode=8, eplb=False)
        native = next(r for r in matrix if r["ep_mode"] == WORLD_SIZE)
        other = next(r for r in matrix if r["ep_mode"] == 64)
        for field in ("environment_identity", "checkpoint_identity", "model_source_identity"):
            with check.assertRaisesRegex(ValueError, field):
                _check_sweep([native, dict(other, **{field: "stale"})])
        next_native = next(r for r in matrix if r["ep_mode"] == WORLD_SIZE and r["global_batch"] != native["global_batch"])
        for field in ("eplb", "routing_mode", "snapshot_id", "input_identity", "snapshot_requests_per_rank"):
            with check.assertRaisesRegex(ValueError, field):
                _check_sweep([native, dict(next_native, **{field: other[field]})])
        for field in ("eplb", "routing_mode", "snapshot_requests_per_rank"):
            with check.assertRaisesRegex(ValueError, f"Cannot compare .*{field}"), patch.object(LOG, "detail"):
                generate_timestamped_report(tmp, provenance=prov, perf_results=[native],
                                            compare_perf_results=[dict(native, **{field: other[field]})])
        with check.assertRaisesRegex(ValueError, "checkpoint_identity"):
            generate_timestamped_report(tmp, provenance=prov, accuracy_result=dict(acc, checkpoint_identity="other"),
                                        perf_results=[native])
        with check.assertRaisesRegex(ValueError, "Separate KV snapshots"):
            generate_timestamped_report(tmp, provenance=prov, accuracy_result=dict(acc, snapshot_id="wrong"),
                                        perf_results=[other])
        for lang in ("zh", "en"):
            with (patch.dict(os.environ, V41_EVAL_LANG=lang), patch.object(LOG, "banner"),
                  patch.object(LOG, "info") as info, patch.object(LOG, "detail")):
                rpaths = generate_timestamped_report(
                    Path(tmp) / lang, provenance=prov, accuracy_result=acc, perf_results=matrix,
                    timestamp_tag="20261212_120000",
                )
                assert Path(rpaths["markdown"]).name == "v41_dspark_eval_report_20261212_120000.md"
                report = load_json(rpaths["json"])
                assert report["overall_status"] == "PASS" and report["language"] == lang
                assert not {"steps", "exact_match_steps", "step0_hidden_metrics"} & report["accuracy"].keys()
                assert "steps" in acc and "step0_hidden_metrics" in acc
                with Path(rpaths["csv"]).open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                assert len(rows) == len(SUPPORTED_EP_MODES) * len(DEFAULT_PER_RANK_BATCHES)
                assert {int(row["per_rank_batch"]) for row in rows} == set(DEFAULT_PER_RANK_BATCHES)
                assert {int(row["global_batch"]) for row in rows} == {64, 128, 256, 512, 1024, 2048}
                assert all(_matches_perf_acceptance(row) for row in report["performance"]["primary"])
                assert report["performance"]["primary"] == sorted(map(_report_perf_row, matrix), key=_row_key)
                assert "host_wall_median_ms" in measured and "global_tok_per_s_slowest" in measured
                for row in [*rows, *report["performance"]["primary"]]:
                    assert "host_wall_median_ms" not in row and not any(k.startswith("global_tok_per_s_") for k in row)
                    assert float(row["per_card_tok_per_s_slowest"]) == 1365.85
                for row, source in zip(rows, report["performance"]["primary"], strict=True):
                    for key in ("routing_mode", "eplb", "snapshot_id", "snapshot_requests_per_rank"):
                        assert row[key] == str(source[key])
                for field in ("target_accept_rate", "planned_accept_rate", "measured_accept_rate"):
                    assert {row[field] for row in rows} == {"3.5"}
                for field, value in _wall_times(measured).items():
                    assert all(float(row[field]) == value for row in rows)
                md = Path(rpaths["markdown"]).read_text(encoding="utf-8")
                terminal = "\n".join(call.args[1] for call in info.call_args_list)
                for name, value in zip(_WALL_LABELS, ("20.5000", "20.6700"), strict=True):
                    assert all(f"{name} (ms)" in text and value in text for text in (md, terminal))
                    assert f"{name} {value} ms" in _perf_line(other)
                for text in (md, terminal):
                    assert t("逐位一致", "bit-exact") not in text and t("隐藏状态", "hidden state") not in text
                assert t("指标口径", "Metric definitions") in md
                assert all(t("转测性能", "Device performance") in text for text in (md, terminal))
                assert all(float(row["device_tpot_ms"]) == round(20.67 / 3.5, 4) for row in rows)
                assert all(_ep_label({"ep_mode": ep}) in md for ep in SUPPORTED_EP_MODES)
                for row in (native, other):
                    assert f"| {_ep_label(row)} | {_routing_label(row)} | {_report_switch(row['eplb'])} |" in md
                    assert f"| {row['snapshot_requests_per_rank']} | {row['snapshot_id']} |" in md
                    assert _perf_profile(row) in terminal and row["snapshot_id"] in terminal
                for text in (md, terminal, _perf_line(other)):
                    assert "DPS" in text and "1,365.85" in text and "10,926.8" not in text and "Host wall" not in text
                assert "5.8571" in md and "3.50000" in md
                assert report["engram_scope"] == "full"
                limited = {
                    "status": "skipped_hbm", "ep_mode": 8, "global_batch": 2048, "per_rank_batch": 256,
                    "hbm_budget_bytes": 96 << 30, "engram_mode": DEFAULT_ENGRAM_MODE,
                    "hbm_plan": {
                        "weights": 45 << 30, "engram": 24 << 30, "kv_cache_pools": 30 << 30, "rope_state_scratch": 1 << 30,
                        "resident_tensors_total": 100 << 30, "ring_heap_reserved": 4 << 30, "estimated_total_with_ring": 104 << 30,
                    },
                }
                cap_paths = generate_timestamped_report(Path(tmp) / lang, provenance=prov, perf_results=[limited])
                cap = load_json(cap_paths["json"])
                assert cap["overall_status"] == "SKIPPED" and not cap["performance"]["primary"]
                assert cap["performance"]["skipped"] == [limited]
                assert t("因显存预算跳过的配置", "Cases skipped for HBM capacity") in Path(cap_paths["markdown"]).read_text()
                with Path(cap_paths["csv"]).open(newline="") as stream:
                    skipped_row, = csv.DictReader(stream)
                assert skipped_row["status"] == "skipped_hbm" and not skipped_row["tpot_slowest_ms"]
                assert all(not skipped_row[key] for key in _wall_times(limited))
                with check.assertRaisesRegex(ValueError, "HBM"):
                    _check_sweep([dict(limited, hbm_budget_bytes=112 << 30)])
                legacy = generate_timestamped_report(
                    Path(tmp) / lang, provenance=prov, accuracy_result=reduced,
                    perf_results=[dict(mock_perf[0], engram_mode="deepinfer")],
                )
                archived = load_json(legacy["json"])
                assert archived["overall_status"] == "ARCHIVED" and archived["engram_scope"] == "reduced-16m"
                assert _legacy_notice() in Path(legacy["markdown"]).read_text(encoding="utf-8")
                assert "reduced-16m" in Path(legacy["csv"]).read_text(encoding="utf-8")
    LOG.info("SELFTEST", LOG.text("[通过 9/15] 中英文报告、JSON 与 CSV", "[PASS 9/15] Automated timestamped report schema (Markdown + JSON + CSV)"))
    from scripts.v41_dspark_eval.data_io import _test_routing, _test_logger, _test_shared_ep8_weights
    from scripts.v41_dspark_eval.runtime import _test_runtime

    _test_routing()
    _test_shared_ep8_weights()
    LOG.info("SELFTEST", LOG.text("[通过 10/15] 专家布局、EP8 权重复用与受控接受数", "[PASS 10/15] EP8..64 placement, EP8 weight reuse and balanced acceptance"))
    from scripts.v41_dspark_eval.weight_cache import test_weight_cache

    _test_runtime()
    test_weight_cache()
    LOG.info("SELFTEST", LOG.text("[通过 11/15] 权重复用与修复、编译缓存与物理设备映射",
                                  "[PASS 11/15] Weight reuse and repair, stale artifacts and physical device mapping"))
    from scripts.v41_dspark_eval.serving_dump import _test_custom_prompts

    _test_accuracy()
    _test_custom_prompts()
    LOG.info("SELFTEST", LOG.text("[通过 12/15] 精度、循环状态与参考轨迹", "[PASS 12/15] Accuracy, state and trace validation"))
    _test_evaluation_pipeline()
    from scripts.v41_dspark_eval.terminal import test_transcript
    from scripts.v41_dspark_eval.versions import test_versions

    _test_logger()
    test_transcript()
    LOG.info("SELFTEST", t("[通过 14/15] 双语进度与纯文本日志", "[PASS 14/15] Bilingual progress and plain-text logs"))
    test_versions()
    LOG.info("SELFTEST", t("[通过 15/15] 版本锁定与隔离检出", "[PASS 15/15] Revision pins and checkout isolation"))
    LOG.info("RESULT", t("CPU 自检完成，跳过项请见上方记录。", "CPU checks completed. See above for any skips."))


# ---------------------------------------------------------------------------
# Subcommand Handlers & Unified CLI
# ---------------------------------------------------------------------------

def _test_evaluation_pipeline() -> None:
    """Verify the shared CLI matrix, measured schedule, resume and paused run."""
    from unittest import TestCase
    from unittest.mock import Mock, patch

    parser = build_parser()
    check = TestCase()
    for changes, dirty in ((" M runtime\n", False), ("M  runtime\n", True),
                           (" M runtime\n M compiler.py\n", True)):
        with patch.object(subprocess, "check_output", side_effect=["a" * 40, "HEAD", changes]):
            assert _git_info(_REPO_ROOT, separate_runtime=True)["dirty"] is dirty
    with patch.object(subprocess, "check_output", side_effect=["a" * 40, "HEAD", " M runtime\n"]):
        assert _git_info(_REPO_ROOT)["dirty"]
    assert DEFAULT_TARGET_ACCEPT_RATE == 3.5
    defaults = _perf_cases(parser.parse_args(["perf"]), {})
    cases = _perf_cases(parser.parse_args(["perf", "--ep-mode", "8,64"]), {})
    assert [(c.ep_mode, c.global_batch) for c in cases] == [
        (ep, gb) for ep in (8, 64) for gb in (64, 128, 256, 512, 1024, 2048)
    ]
    assert len({c.artifact_case_key for c in cases}) == 12
    assert defaults == [case for case in cases if case.ep_mode == 64]
    assert _perf_modes("all") == SUPPORTED_EP_MODES and _perf_modes(64) == (64,)
    for invalid in ([], [8, 8], [8, 4], [8, True], "8,,64", "0"):
        with check.assertRaises(ValueError):
            _perf_modes(invalid)
    assert all(c.compiled_per_rank_batch == c.per_rank_batch for c in cases)
    with check.assertRaisesRegex(ValueError, "global_batches"):
        _perf_cases(parser.parse_args(["perf"]), {"global_batches": [8]})
    assert DSPARK_SPEC_TOKENS == 3 and DECODE_SEQ == 4
    no_replicas = _perf_cases(parser.parse_args(["perf", "--no-eplb"]), {})
    assert no_replicas == [replace(c, eplb=False) for c in defaults]
    for case, legacy in zip(defaults, no_replicas, strict=True):
        topo = case.expert_topology
        assert (topo.target_logical_experts, topo.draft_logical_experts) == (48, 16)
        assert (topo.target_local_physical_slots, topo.draft_local_physical_slots) == (7, 3)
        assert case.artifact_case_key != legacy.artifact_case_key
    explicit = parser.parse_args(["perf", "--routing-mode", "real", "--eplb"])
    assert all(c.eplb and c.routing_mode == "real" for c in _perf_cases(explicit, {}))
    assert _perf_cases(parser.parse_args(["perf"]), {"routing_mode": "real", "eplb": True}) == _perf_cases(explicit, {})
    with check.assertRaises(ValueError):
        _perf_cases(parser.parse_args(["perf"]), {"routing_mode": {"65": "balanced"}})
    assert parser.parse_args(["--compact", "doctor"]).verbosity == "compact"
    assert parser.parse_args(["report", "--verbose"]).verbosity == "verbose"
    with patch.object(LOG, "detail") as event, patch.object(LOG, "info"), patch.dict(os.environ, V41_EVAL_VERBOSITY="verbose"):
        _show_saved_results(None, [{
            "ep_mode": 64, "global_batch": 8, "per_rank_batch": 1, "measured_accept_rate": 3.5,
            "tpot_slowest_ms": 2.1278, "timing_source": "host_wall_ms",
        }], [])
        assert any("2.1278" in call.args[1] and "3.50000" in call.args[1] for call in event.call_args_list)
    assert {c.engram_mode for c in cases} == {"device-full"}
    for case in cases:
        heap = case.ring_heap_bytes()[0]
        assert 0 < heap <= 16 * 1024 ** 3 and heap & (heap - 1) == 0
        argv = case.build_model_argv()
        assert argv[argv.index("--engram-parallel-size") + 1] == "8"
        assert argv[argv.index("--engram-table-rows") + 1] == str(ENGRAM_TABLE_ROWS)
        assert case.accept_control
        assert case.eplb and "--eplb" in argv and "--no-eplb" not in argv
        assert case.routing_mode == ("real" if case.ep_mode == 8 else "balanced")
        assert ("--balanced-routing" in argv) == (case.ep_mode == 64)
        schedule = _accept_schedule(3, 10, case.per_rank_batch, DEFAULT_TARGET_ACCEPT_RATE)
        assert torch.equal(schedule[3:], _accept_schedule(0, 10, case.per_rank_batch, DEFAULT_TARGET_ACCEPT_RATE))
        assert bool((schedule.double().mean(dim=(1, 2)) == 3.5).all())
        assert bool((schedule[3:].sum(dim=0) == 35).all())
        initial = torch.full((WORLD_SIZE, case.per_rank_batch), PERF_CONTEXT_TOKENS, dtype=torch.int32)
        final = torch.zeros((WORLD_SIZE, case.per_rank_batch, 16), dtype=torch.int32)
        final[:, :, STATE_VALID] = 1
        final[:, :, STATE_ANCHOR] = initial + schedule.sum(0)
        final[:, :, STATE_COMMITTED] = final[:, :, STATE_ANCHOR]
        _check_perf_slots(initial, final, schedule)
        final[-1, -1, STATE_COMMITTED] -= 1
        with check.assertRaisesRegex(RuntimeError, "advance"):
            _check_perf_slots(initial, final, schedule)
    perf = dict(ep_mode=32, weight_bank_size=1, draft_weight_bank_size=1, eplb_max_replicas=4)
    for command in ("prepare", "perf", "run"):
        args = parser.parse_args([command, "--batches", "64", "--no-packed-routed-weights", "--enable-chip-swimlane", "1"])
        with check.assertRaisesRegex(ValueError, "target_accept_rate"):
            _perf_cases(args, dict(perf, target_accept_rate=3.0))
        with check.assertRaisesRegex(ValueError, "accept_control"):
            _perf_cases(args, dict(perf, accept_control=False))
        if command != "prepare":
            with check.assertRaisesRegex(ValueError, "enable_chip_swimlane"):
                _perf_cases(args, perf)
            args.enable_chip_swimlane = 0
        case, = _perf_cases(args, perf)
        assert (case.ep_mode, case.weight_bank_size, case.draft_weight_bank_size, case.eplb_max_replicas) == (32, 1, 1, 4)
        assert not case.packed_routed_weights and case.enable_chip_swimlane == int(command == "prepare")

    with tempfile.TemporaryDirectory() as tmp:
        wd = Path(tmp)
        # Keep the cold-cache and paused-dump checks independent of any site installation.
        cfg = default_config_template(workdir=wd, model_dir=wd / "model")
        cfg["paths"]["weight_cache_dir"] = str(wd / "weights")
        save_json(wd / "config.json", cfg)
        _check_accuracy_options(cfg["accuracy"])
        for invalid in ({"ep_mode": 64}, {"eplb": True}, {"routing_mode": "balanced"}):
            with check.assertRaises(ValueError):
                _check_accuracy_options(invalid)
        prompts = wd / "custom-questions.txt"
        prompts.write_text("Request A\nRequest B\n", encoding="utf-8")
        native = _ep8_dump_options(parser.parse_args(["perf"]), cfg)
        assert native["requests_per_rank"] == EP8_SOURCE_REQUESTS and native["prompts_file"] is None
        assert native["dataset_dir"] == cfg["dump"]["dataset_dir"]
        assert _ep8_snapshot(parser.parse_args(["run"]), cfg, wd) != Path(cfg["paths"]["snapshot_dir"])
        with check.assertRaises(ValueError):
            _ep8_dump_options(parser.parse_args(["perf", "--ep8-prompts-file", str(prompts)]), cfg)
        duplicates = wd / "duplicates.txt"
        duplicates.write_text("Same question\n" * (WORLD_SIZE * EP8_SOURCE_REQUESTS), encoding="utf-8")
        with check.assertRaises(ValueError):
            _ep8_dump_options(parser.parse_args(["perf", "--ep8-prompts-file", str(duplicates)]), cfg)
        dedicated = parser.parse_args(["dump", "--ep8-perf", "--config", str(wd / "config.json")])
        with patch.dict(globals(), {"run_serving_dump": Mock()}):
            _cmd_dump(dedicated)
            capture = run_serving_dump.call_args.kwargs
            assert capture["output_dir"] == wd / "snapshots" / "full_128k_r8"
            assert capture["requests_per_rank"] == 8 and capture["prompt_tokens"] == PERF_CONTEXT_TOKENS
            assert capture["prompts_file"] is None and not capture["question_only"]
            assert capture["dataset_dir"] == cfg["dump"]["dataset_dir"]
            assert capture["prefill_chunk_tokens"] == 4096
            for flag in ("--ep8-prompts-file", "--ep8-snapshot-dir"):
                with check.assertRaisesRegex(ValueError, "--ep8-perf"):
                    _cmd_dump(parser.parse_args(["dump", flag, str(wd)]))
            shared = cfg["paths"]["snapshot_dir"]
            with check.assertRaisesRegex(ValueError, "separate EP8"):
                _cmd_dump(parser.parse_args(["dump", "--ep8-perf", "--config", str(wd / "config.json"),
                                             "--output-dir", shared]))
            assert run_serving_dump.call_count == 1
        with check.assertRaisesRegex(ValueError, "requests_per_rank"):
            _check_request_config(native, {"pool_geometry": {"prompt_tokens": 131072, "requests_per_rank": 1}},
                                  performance=True)
        options = _dump_options(parser.parse_args(["run", "--prompts-file", str(prompts)]), cfg)
        geometry = {"prompt_tokens": PERF_CONTEXT_TOKENS, "requests_per_rank": 1}
        recorded = dict(geometry, prompts_file_sha256=prompts_file_digest(prompts, WORLD_SIZE),
                        background_dataset_id=prompt_bank.default_directory().name)
        manifest = {"pool_geometry": geometry, "dump_config": recorded}
        _check_request_config(options, manifest, performance=True)
        with check.assertRaises(ValueError):
            _check_request_config(cfg["dump"], manifest, performance=True)
        with patch.object(public_cache, "catalog", return_value={"replay": {"consumers": {"tested": "consumer"}}}):
            with patch.object(public_cache, "model_revision", return_value="untested"):
                with patch.dict(os.environ, V41_EVAL_VERSION_MODE="fixed"):
                    assert not public_cache.verified_consumer("consumer")
                with patch.dict(os.environ, V41_EVAL_VERSION_MODE="latest"):
                    assert public_cache.verified_consumer("consumer")
                    assert not public_cache.verified_consumer("different")
        prompts.write_text("Request C\n", encoding="utf-8")
        with check.assertRaises(ValueError):
            _check_request_config(options, manifest, performance=True)
        with check.assertRaises(ValueError):
            _check_request_config({}, {"pool_geometry": dict(geometry, prompt_tokens=512)}, performance=True)
        with check.assertRaises(ValueError):
            _check_request_config({"prompt_tokens": 512}, None, performance=True)
        assert cfg["perf"]["target_accept_rate"] == 3.5 and cfg["perf"]["accept_control"] is True
        assert cfg["dump"]["prompt_tokens"] == 131072 and cfg["dump"]["warmup_steps"] > 0
        assert cfg["accuracy"]["ep_mode"] == 8 and cfg["accuracy"]["eplb"] is False
        assert cfg["perf"]["ep_mode"] == [64] and cfg["hardware"]["hbm_gib_per_card"] == 96
        for stage in ("prepare", "perf", "run"):
            args = parser.parse_args([stage])
            assert _perf_cases(args, {}) == _perf_cases(args, cfg["perf"]) == defaults
            previous = dict(cfg["perf"], eplb={"8": True, "64": False})
            assert _perf_cases(args, previous) == no_replicas
            assert _perf_cases(parser.parse_args([stage, "--eplb"]), previous) == defaults
            assert _perf_cases(parser.parse_args([stage, "--no-eplb"]), cfg["perf"]) == no_replicas
            assert _perf_cases(args, dict(cfg["perf"], ep_mode=[8, 64])) == cases
            assert _perf_cases(parser.parse_args([stage, "--ep-mode", "8,64"]), cfg["perf"]) == cases
            native_only = _perf_cases(parser.parse_args([stage, "--ep-mode", "8"]), cfg["perf"])
            assert native_only == [case for case in cases if case.ep_mode == 8]
            all_modes = _perf_cases(parser.parse_args([stage, "--ep-mode", "all"]), cfg["perf"])
            assert {case.ep_mode for case in all_modes} == set(SUPPORTED_EP_MODES)
        result = Mock(side_effect=lambda request: {
            "global_batch": request["global_batch"], "ep_mode": 64, "accept_control": request["accept_control"],
            "batch_unit": "per_card", "decode_calls_per_step": 1, "verified_requests": request["global_batch"],
            "per_rank_batch": 8, "compiled_per_rank_batch": 8, "per_rank_verify_rows": 32,
            "measured_active_width": 4, "mtp_pool_rows_per_rank": 195,
            "rounds": request["rounds"],
            "strace": {"per_rank_dispatches_per_round": {str(r): [1] * request["rounds"] for r in range(WORLD_SIZE)}},
            "target_accept_rate": request["target_accept_rate"], "planned_accept_rate": 3.5, "measured_accept_rate": 3.5,
        })
        case = _perf_cases(parser.parse_args(["perf", "--ep-mode", "64", "--batches", "8"]), {})[0]
        artifact = wd / "artifacts" / case.artifact_case_key / "manifest.json"
        save_json(artifact, {"version": 1})
        common = ["--config", str(wd / "config.json"), "--batches", "8"]
        banks = [wd / "layer1", wd / "layer14"]
        warm = Mock()
        with patch.dict(globals(), {
            "LOG": Mock(text=LOG.text), "engram_checkpoint_files": Mock(return_value=banks.copy()),
            "warm_page_cache": warm, "bootstrap_python_paths": Mock(),
        }):
            _cmd_prepare(parser.parse_args(["prepare", *common, "--skip-compile", "--skip-prepack", "--warm-cache"]))
            assert warm.call_args.args[0] == banks
            launch = Mock()
            with patch.dict(globals(), {"_run_dump_worker": launch}):
                _cmd_prepare(parser.parse_args(["prepare", *common, "--skip-compile", "--skip-prepack",
                                                "--question-only", "--serving-precompile"]))
                assert "--question-only" in launch.call_args.args[-1]
        args = parser.parse_args(["perf", *common, "--synthetic-kv", "--synthetic-weights",
                                  "--output-dir", tmp, "--resume", "--no-report"])
        with patch.dict(globals(), {
            "LOG": Mock(text=LOG.text), "validate_artifact": Mock(), "collect_environment_provenance": Mock(return_value={}),
            "checkpoint_identity": Mock(return_value="test"), "suite_build_identity": Mock(return_value="test"),
            "_run_perf_request": result,
        }):
            _cmd_perf(args)
            _cmd_perf(args)
            assert result.call_count == 1
            assert result.call_args.args[0]["target_accept_rate"] == 3.5
            assert result.call_args.args[0]["global_batch"] == 64
            cache = wd / "ep64" / "gb64.json"
            for field, value in (("decode_calls_per_step", 2), ("compiled_per_rank_batch", 4),
                                 ("strace", {}), ("strace", {"per_rank_dispatches_per_round": {"0": [1] * 10}}),
                                 ("verified_requests", 63), ("mtp_pool_rows_per_rank", 192), ("measured_active_width", 3)):
                invalid = dict(load_json(cache), **{field: value})
                assert not _is_native_result(invalid)
                with check.assertRaisesRegex(ValueError, "native batch"):
                    _check_sweep([invalid])
            stale = dict(load_json(cache), measured_accept_rate=3.0)
            with check.assertRaisesRegex(ValueError, "Inconsistent acceptance"):
                _check_sweep([stale])
            save_json(cache, stale)
            _cmd_perf(args)
            assert result.call_count == 2 and _matches_perf_acceptance(load_json(cache))
            args.rounds = 100
            _cmd_perf(args)
            save_json(artifact, {"version": 2})
            _cmd_perf(args)
            assert result.call_count == 4
            args.device_gap = "auto"
            with check.assertRaisesRegex(ValueError, "Different device gap policy"):
                _cmd_perf(args)
            args.output_dir = wd / "paced"
            _cmd_perf(args)
            assert result.call_args.args[0]["device_gap"] == "auto"
            assert load_json(args.output_dir / "ep64" / "gb64.json")["run_identity"] != load_json(cache)["run_identity"]

            snap = Path(cfg["paths"]["snapshot_dir"])
            native_snap = Path(cfg["paths"]["ep8_snapshot_dir"])
            native_marker = native_snap / "_prefill_ckpt" / "ckpt_meta.pt"
            native_marker.parent.mkdir(parents=True)
            native_marker.touch()
            native_args = parser.parse_args([
                "run", "--config", str(wd / "config.json"), "--ep-mode", "8",
                "--skip-accuracy", "--skip-prepare", "--dump-if-missing",
            ])
            with patch.dict(globals(), {"_run_dump_worker": Mock()}):
                assert _cmd_run(native_args) == 0
                flags = _run_dump_worker.call_args.args[-1]
                assert "--ep8-perf" in flags and flags[flags.index("--output-dir") + 1] == str(native_snap)
            marker = snap / "_prefill_ckpt" / "ckpt_meta.pt"
            marker.parent.mkdir(parents=True)
            marker.touch()
            args = parser.parse_args(["run", *common, "--skip-prepare", "--dump-if-missing", "--prompts-file", str(prompts)])
            with patch.object(subprocess, "run") as sub, patch.dict(globals(), {
                "run_accuracy_eval": Mock(),
            }):
                assert _cmd_run(args) == 0 and not run_accuracy_eval.called
                sub.assert_called_once()
                cmd = sub.call_args.args[0]
                assert "--ep8-perf" not in cmd and cmd[cmd.index("--output-dir") + 1] == str(snap)
                assert cmd[2] == "dump" and cmd[cmd.index("--config") + 1] == str(wd / "config.json")
                assert cmd[cmd.index("--prepacked-dir") + 1] == str(args.prepacked_dir)
                assert cmd[cmd.index("--prompts-file") + 1] == str(prompts.resolve())
                direct = parser.parse_args(["run", *common, "--skip-perf", "--skip-prepare", "--dump-if-missing",
                                            "--question-only", "--sample-question", "Test", "--verify-steps", "5"])
                chat = question_snapshot_dir(wd, "Test")
                assert chat != snap and "Test" not in chat.name
                (chat / "_prefill_ckpt").mkdir(parents=True)
                (chat / "_prefill_ckpt/ckpt_meta.pt").touch()
                assert _cmd_run(direct) == 0
                cmd = sub.call_args.args[0]
                assert "Test" not in cmd and "--question-only" in cmd
                assert cmd[cmd.index("--verify-steps") + 1] == "5"
                assert cmd[cmd.index("--output-dir") + 1] == str(chat)
    LOG.info("SELFTEST", LOG.text("[通过 13/15] 评测矩阵与断点续跑", "[PASS 13/15] Matrix, acceptance, CLI, cache invalidation and paused dump"))


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg_file = _load_optional_config(args.config)
    paths_cfg = cfg_file.get("paths", {})
    mdir = Path(args.model_dir or paths_cfg.get("model_dir") or default_model_dir()).resolve()
    wd = Path(args.workdir or paths_cfg.get("workdir") or default_workdir()).resolve()
    sdir_raw = args.serving_dir or paths_cfg.get("serving_dir")
    sdir = Path(sdir_raw).resolve() if sdir_raw else default_serving_dir(wd)

    prov = collect_environment_provenance(model_dir=mdir, workdir=wd, serving_dir=sdir)
    t = LOG.text
    LOG.banner(t("评测环境与数据", "Environment and inputs"), {
        t("主机", "Host"): f"{prov['hostname']}  ·  {prov['os']}",
        "Python / PyTorch": f"{prov['python_version']} / {prov['torch_version']}",
        "CANN": prov["cann_home"], "PTOAS": prov["ptoas_root"],
        t("模型目录", "Checkpoint"): str(mdir), t("工作目录", "Working directory"): str(wd),
    })
    if not mdir.is_dir():
        LOG.info("WARNING", t("未找到本地模型权重。", "Checkpoint directory not found."))
    prepacked_root = args.prepacked_dir
    LOG.info("ASSETS", t("权重目录  ", "Packed weights  ") + str(prepacked_root))
    ready = (prepacked_root / "shared_backbone/manifest.json").is_file()
    LOG.info("ASSETS", t("主干权重已打包", "Backbone packed") if ready else t("主干权重待打包", "Backbone not packed"))
    for manifest in sorted((prepacked_root / "routed").glob("*/manifest.json")):
        rank0 = manifest.parent / "rank0.safetensors"
        pct = file_page_cache_pct(rank0) if rank0.is_file() else None
        status = t("首卡缓存 ", "Rank 0 in page cache ") + f"{pct:.0f}%" if pct is not None else "—"
        LOG.info("ASSETS", f"{manifest.parent.name}  ·  {status}")
    artifacts = list((wd / "artifacts").glob("*/ready.txt"))
    revision = public_cache.model_revision()
    archives = public_cache.catalog()["programs"].get(revision, {}).get("archives", {})
    installed = sum((public_cache.ROOT / "artifacts" / revision / (key + ".zip")).is_file() for key in archives)
    LOG.info("ASSETS", t(f"本地编译标记 {len(artifacts)} 个，公共预编译包 {installed} 个，使用前将核验版本。",
                         f"Found {len(artifacts)} local build markers and {installed} site programs. Checked before use."))
    snapshots = sorted(p.parent.name for p in (wd / "snapshots").glob("*/manifest.json"))
    LOG.info("ASSETS", t("本地 KV 快照  ", "Local KV snapshots  ") + (", ".join(snapshots) or "—"))
    _snapshot_input(args, cfg_file, wd, mdir, perf_only=True)

    if args.self_test:
        if not __debug__:
            raise RuntimeError("Run CPU checks without Python optimization (-O)")
        run_cpu_self_tests(model_dir=mdir, workdir=wd, serving_dir=sdir)
    return 0


def _cmd_init_config(args: argparse.Namespace) -> int:
    out_path = Path(args.output).resolve()
    tpl = default_config_template(
        model_dir=args.model_dir,
        workdir=args.workdir,
        serving_dir=args.serving_dir,
        dataset_dir=args.dataset_dir,
    )
    tpl["version_mode"] = version_mode(args, {})
    tpl["pins"] = resolve_pins(args, {})
    tpl["show_sample"] = getattr(args, "show_sample", None)
    for field in ("lib_dir", "pypto_src", "simpler_root", "ptoas_root", "log_dir", "weight_cache_dir"):
        if getattr(args, field, None):
            tpl["paths"][field] = str(getattr(args, field).resolve())
    save_json(out_path, tpl)
    LOG.info("CONFIG", LOG.text("配置已写入  ", "Configuration saved  ") + str(out_path))
    LOG.info("CONFIG", f"python scripts/v41_dspark_eval/eval.py sync --config {shlex.quote(str(out_path))}")
    return 0


def _cmd_prepare(args: argparse.Namespace, *, readers: ExitStack | None = None) -> int:
    cfg_file = _load_optional_config(args.config)
    paths_cfg = cfg_file.get("paths", {})
    perf_cfg = cfg_file.get("perf", {})
    acc_cfg = cfg_file.get("accuracy", {})

    mdir = Path(args.model_dir or paths_cfg.get("model_dir") or default_model_dir()).resolve()
    wd = Path(args.workdir or paths_cfg.get("workdir") or default_workdir()).resolve()
    sdir_raw = args.serving_dir or paths_cfg.get("serving_dir")
    sdir = Path(sdir_raw).resolve() if sdir_raw else default_serving_dir(wd)
    pp_dir = cache_path(args, paths_cfg, mdir, wd, writing=not args.skip_prepack)
    art_root = Path(args.artifacts_root or (wd / "artifacts")).resolve()

    bootstrap_python_paths(serving_dir=sdir)
    cases = [] if args.skip_perf else _perf_cases(args, perf_cfg)
    if args.include_eplb_off:
        cases.extend([replace(c, eplb=False) for c in cases if c.eplb])
    acc_tp = int(acc_cfg.get("lm_head_tp", 8))
    acc_engram = args.engram_mode or acc_cfg.get("engram_mode", DEFAULT_ENGRAM_MODE)
    if not args.skip_accuracy:
        _check_accuracy_options(acc_cfg)
        cases.insert(0, EvalCaseConfig(8, False, 128, lm_head_tp=acc_tp, engram_mode=acc_engram))
    # Native EP8 with and without EPLB reads the same immutable expert banks.
    profiles = {topo.weight_profile: topo for topo in (backing_topology(c.expert_topology) for c in cases)}
    compile_cases = {case.artifact_case_key: case for case in cases}
    t = LOG.text
    LOG.banner(t("离线准备  ·  CPU", "Offline preparation  ·  CPU"), {
        t("模型目录", "Checkpoint"): str(mdir), t("权重目录", "Packed weights"): str(pp_dir),
        t("编译目录", "Builds"): str(art_root), t("专家配置", "Profiles"): ", ".join(profiles),
        t("待核验的编译配置", "Programs to check"): len(compile_cases) if not args.skip_compile else 0,
    })

    if not args.skip_prepack:
        LOG.detail("PREPARE", t("核验共享主干和专家权重缓存，缺少的配置将重新打包。",
                                "Checking backbone and expert caches. Missing profiles will be packed."))
        if args.prepacked_dir:
            prepack_shared_backbone(mdir, pp_dir, force=args.force)
            for topo in profiles.values():
                prepack_routed_profile(mdir, pp_dir, topo, force=args.force)
        else:
            pp_dir = prepare_cached_weights(
                mdir, pp_dir, list(profiles.values()), force=args.force, readers=readers,
                public=public_weights(args, paths_cfg, pp_dir.parent.name),
            )
        if readers is not None:
            args.prepacked_dir = pp_dir

    if not args.skip_compile:
        public_cache.private_output(art_root)
        for idx, case in enumerate(compile_cases.values(), 1):
            LOG.info("PREPARE", f"[{idx}/{len(compile_cases)}] " + t("核验编译产物  ", "Checking program  ")
                     + case.artifact_case_key)
            optimize = _option(args, perf_cfg, "optimize_host_orch", True)
            if not args.artifacts_root and not args.force and args.prebuild_l2:
                import_site_program(art_root / case.artifact_case_key, case, optimize_host_orch=optimize)
            compile_case_subprocess(
                case, art_root, force=args.force, prebuild_l2=args.prebuild_l2,
                optimize_host_orch=optimize,
            )

    if args.serving_precompile:
        # Weight packing imports model config with different shape defaults.
        # Serving must import its topology in a fresh interpreter.
        dump_cfg = cfg_file.get("dump", {})
        _run_dump_worker(args, mdir, wd, sdir, [
            "--precompile-only",
            *(["--question-only"] if args.question_only else []),
            "--engram-mode", args.engram_mode or dump_cfg.get("engram_mode", acc_engram),
            "--lm-head-tp", str(dump_cfg.get("lm_head_tp", acc_tp)),
        ])

    if args.warm_cache:
        warm_files = engram_checkpoint_files(mdir)
        LOG.detail("WARMCACHE", t(f"已定位 {len(warm_files)} 个完整 Engram 权重文件。",
                                  f"Located {len(warm_files)} full Engram checkpoint files."))
        with read_weights(pp_dir) as packed:
            shared_dir = packed / "shared_backbone"
            for fn in ("heads_and_engram.safetensors", "backbone_layers.safetensors", "draft_shared.safetensors"):
                if (shared_dir / fn).is_file():
                    warm_files.append(shared_dir / fn)
            for profile in profiles:
                rdir = packed / "routed" / profile
                warm_files.extend(sorted(rdir.glob("rank*.safetensors")))
            if not args.skip_accuracy or any(c.ep_mode != WORLD_SIZE for c in cases):
                snap_dir = _snapshot_input(args, cfg_file, wd, mdir, perf_only=args.skip_accuracy)
                warm_files.extend(sorted((Path(snap_dir) / "pools").glob("*.lz4b")))
            if any(c.ep_mode == WORLD_SIZE for c in cases):
                warm_files.extend(sorted((_ep8_snapshot(args, cfg_file, wd) / "pools").glob("*.lz4b")))
            LOG.detail("WARMCACHE", t(f"已定位 {len(warm_files)} 个文件，先读取缓存驻留率。",
                                       f"Located {len(warm_files)} files. Checking page residency before reading."))
            warm_page_cache(warm_files, label=t("权重与 KV 快照", "weights & KV snapshot files"))

    LOG.info("RESULT", t("离线准备完成", "Offline preparation completed"))
    return 0


def _run_dump_worker(
    args: argparse.Namespace, model_dir: Path, workdir: Path, serving_dir: Path | None, flags: list[str],
) -> None:
    LOG.info("RUN", LOG.text("启动独立的 serving 进程", "Starting an isolated serving process"))
    cmd = [sys.executable, str(Path(__file__).resolve()), "dump",
           "--model-dir", str(model_dir), "--workdir", str(workdir)]
    if args.config:
        cmd.extend(["--config", str(args.config.resolve())])
    if args.prepacked_dir:
        cmd.extend(["--prepacked-dir", str(args.prepacked_dir)])
    if serving_dir:
        cmd.extend(["--serving-dir", str(serving_dir)])
    env = dict(os.environ)
    if getattr(args, "sample_question", None):
        env["V41_EVAL_QUESTION"] = args.sample_question
    subprocess.run([*cmd, *flags], check=True, env=env)


def _cmd_dump(args: argparse.Namespace) -> int:
    cfg_file = _load_optional_config(args.config)
    paths_cfg = cfg_file.get("paths", {})
    hw_cfg = cfg_file.get("hardware", {})
    mdir = Path(args.model_dir or paths_cfg.get("model_dir") or default_model_dir()).resolve()
    wd = Path(args.workdir or paths_cfg.get("workdir") or default_workdir()).resolve()
    if args.ep8_perf:
        if (args.question_only or args.sample_question or args.prompts_file
                or args.requests_per_rank not in (None, EP8_SOURCE_REQUESTS)
                or args.prompt_tokens not in (None, PERF_CONTEXT_TOKENS)):
            raise ValueError("Use --ep8-prompts-file with --ep8-perf and eight 128K requests per card")
        dump_cfg = _ep8_dump_options(args, cfg_file)
        args.output_dir = args.output_dir or _ep8_snapshot(args, cfg_file, wd)
        shared = paths_cfg.get("snapshot_dir") or wd / "snapshots" / "full_128k_r1"
        if args.output_dir.resolve() == Path(shared).resolve():
            raise ValueError("Use a separate EP8 performance snapshot directory")
    elif args.ep8_prompts_file or args.ep8_snapshot_dir:
        raise ValueError("Use --ep8-perf with --ep8-prompts-file or --ep8-snapshot-dir")
    else:
        dump_cfg = _dump_options(args, cfg_file)
    dataset_dir = dump_cfg.get("dataset_dir")
    sdir_raw = args.serving_dir or paths_cfg.get("serving_dir")
    sdir = Path(sdir_raw).resolve() if sdir_raw else default_serving_dir(wd)
    engram_mode = str(args.engram_mode or dump_cfg.get("engram_mode", DEFAULT_ENGRAM_MODE))
    engram_layout(engram_mode)
    lm_head_tp = int(args.lm_head_tp if args.lm_head_tp is not None else dump_cfg.get("lm_head_tp", 8))

    question_only = _option(args, dump_cfg, "question_only", False)
    requests_per_rank = int(_option(args, dump_cfg, "requests_per_rank", 1))
    if args.precompile_only:
        run_serving_precompile(
            question_only=question_only, requests_per_rank=requests_per_rank,
            model_dir=mdir, workdir=wd, serving_dir=sdir,
            prebuilt_dir=args.prebuilt_dir, engram_mode=engram_mode, lm_head_tp=lm_head_tp,
        )
        return 0

    prompt_tokens = int(args.prompt_tokens if args.prompt_tokens is not None else dump_cfg.get("prompt_tokens", PERF_CONTEXT_TOKENS))
    prompts_file = dump_cfg.get("prompts_file")
    configured = paths_cfg.get("snapshot_dir")
    if configured and Path(configured).resolve() == wd / "snapshots" / "full_128k_r1":
        configured = None
    out_dir = Path(
        args.output_dir or configured or (wd / "snapshots" / f"full_{prompt_tokens // 1024}k_r{requests_per_rank}")
    ).resolve()
    question = dump_cfg.get("sample_question")
    if args.last_prompt_token and not args.output_dir:
        raise ValueError("--last-prompt-token requires a separate explicit output directory")
    if question_only and not question:
        raise ValueError("--question-only requires --sample-question")
    if question_only and not args.output_dir:
        out_dir = question_snapshot_dir(wd, question)
    public_cache.private_output(out_dir)
    if question_only and args.prompt_tokens is not None:
        raise ValueError("--question-only determines the prompt length. Omit --prompt-tokens.")
    if question:
        from scripts.v41_dspark_eval.serving_dump import sample_enabled, sample_line

        custom = question_only or bool(prompts_file) or question != DEFAULT_SAMPLE_QUESTION
        if sample_enabled(custom) and 0 < len(sample_line(question)) <= 240:
            LOG.info("PROMPT", LOG.text("首个请求的末尾问题  ", "Final question for request 0  ") + sample_line(question))
    run_serving_dump(
        output_dir=out_dir,
        device=str(args.device or hw_cfg.get("devices", "0,1,2,3,4,5,6,7")),
        model_dir=mdir,
        workdir=wd,
        serving_dir=sdir,
        prepacked_dir=args.prepacked_dir,
        prebuilt_dir=args.prebuilt_dir,
        prompt_tokens=prompt_tokens,
        prefill_chunk_tokens=int(args.prefill_chunk_tokens if args.prefill_chunk_tokens is not None else dump_cfg.get("prefill_chunk_tokens", 2048)),
        requests_per_rank=requests_per_rank,
        decode_anchor="last_prompt_token" if args.last_prompt_token else "prefill_output",
        warmup_steps=int(args.warmup_steps if args.warmup_steps is not None else (
            0 if question_only or args.last_prompt_token else dump_cfg.get("warmup_steps", 2))),
        verify_steps=int(args.verify_steps if args.verify_steps is not None else dump_cfg.get("verify_steps", 16)),
        lm_head_tp=lm_head_tp,
        engram_mode=engram_mode,
        temperature=float(args.temperature if args.temperature is not None else dump_cfg.get("temperature", 0.0)),
        top_p=float(args.top_p if args.top_p is not None else dump_cfg.get("top_p", 1.0)),
        seed=int(args.seed if args.seed is not None else dump_cfg.get("seed", 2026)),
        prompts_file=Path(prompts_file) if prompts_file else None,
        dataset_dir=dataset_dir,
        sample_question=question,
        question_only=question_only,
        resumable=bool(args.resumable if args.resumable is not None else dump_cfg.get("resumable", False)),
        max_wall_sec=float(args.max_wall_sec if args.max_wall_sec is not None else dump_cfg.get("max_wall_sec", 0.0)),
    )
    return 0


def _cmd_accuracy(args: argparse.Namespace) -> int:
    cfg_file = _load_optional_config(args.config)
    paths_cfg = cfg_file.get("paths", {})
    hw_cfg = cfg_file.get("hardware", {})
    acc_cfg = cfg_file.get("accuracy", {})

    mdir = Path(args.model_dir or paths_cfg.get("model_dir") or default_model_dir()).resolve()
    wd = Path(args.workdir or paths_cfg.get("workdir") or default_workdir()).resolve()
    snap = _snapshot_input(args, cfg_file, wd, mdir, perf_only=False)

    _check_accuracy_options(acc_cfg)
    dump = _accuracy_request_config(args, cfg_file, snap)
    if not args.snapshot_dir and dump.get("question_only") and dump.get("sample_question"):
        snap = question_snapshot_dir(wd, dump["sample_question"])
    sdir = args.serving_dir or paths_cfg.get("serving_dir")
    bootstrap_python_paths(Path(sdir) if sdir else default_serving_dir(wd))
    res = run_accuracy_eval(
        snapshot_dir=Path(snap), request_config=dump,
        device=str(args.device or hw_cfg.get("devices", "0,1,2,3,4,5,6,7")),
        model_dir=mdir,
        workdir=wd,
        prepacked_dir=args.prepacked_dir,
        artifacts_root=args.artifacts_root,
        artifact_dir=args.artifact_dir,
        output_dir=args.output_dir,
        lm_head_tp=args.lm_head_tp if args.lm_head_tp is not None else acc_cfg.get("lm_head_tp"),
        engram_mode=args.engram_mode or acc_cfg.get("engram_mode"),
        max_steps=args.max_steps if args.max_steps is not None else acc_cfg.get("max_steps"),
        accuracy_mode=args.accuracy_mode or acc_cfg.get("mode", "strict"),
        conf_atol=float(args.conf_atol if args.conf_atol is not None else acc_cfg.get("conf_atol", 1e-4)),
        host_trace=args.host_trace,
        emit_report=not args.no_report,
        command_line=_command_line(),
    )
    return 0 if res["passed"] else 1


def _accuracy_request_config(args: argparse.Namespace, config: dict, snapshot: Path) -> dict:
    """Bind accuracy to an explicit snapshot, including custom 16K/128K captures.

    The ordinary config describes the 128K performance capture. Accuracy is
    also used with separately captured 16K and long-question snapshots, so the
    snapshot manifest is the source of prompt geometry for that path. Custom
    captures intentionally omit the dataset directory and rely on their signed
    manifest instead of requiring a private continuation artifact.
    """
    dump = _dump_options(args, config)
    if not getattr(args, "snapshot_dir", None):
        return dump
    manifest_path = Path(snapshot) / "manifest.json"
    if not manifest_path.is_file():
        return dump
    manifest = load_json(manifest_path)
    geometry = manifest.get("pool_geometry", {})
    recorded = manifest.get("dump_config", {})
    for name in ("prompt_tokens", "requests_per_rank"):
        if name in geometry:
            dump[name] = geometry[name]
    for name in ("lm_head_tp", "engram_mode", "temperature", "top_p", "seed"):
        if name in recorded:
            dump[name] = recorded[name]
    dump["question_only"] = bool(recorded.get("question_only", False))
    dump.pop("prompts_file", None)
    if recorded.get("dataset_id"):
        # Natural dataset captures must still bind to the released prompt bank.
        dump["dataset_dir"] = dump.get("dataset_dir") or str(prompt_bank.default_directory())
    else:
        # Custom long questions are authenticated by the snapshot manifest and
        # source fingerprint. Do not force a private continuation or a dataset
        # path that changes the request contract.
        dump.pop("dataset_dir", None)
        dump["sample_question"] = None
    return dump


def _file_identity(path: Path, *, logical: Path | None = None) -> str:
    """Bind a result to input metadata and the generation of large payload files."""
    digest = hashlib.sha256(str(logical or path.resolve()).encode())
    for item in sorted(path.rglob("*")):
        if not item.is_file() or (item.name != "manifest.json" and item.suffix not in (".pt", ".safetensors", ".lz4b")):
            continue
        stat = item.stat()
        digest.update(f"{item.relative_to(path)}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        if item.name in ("manifest.json", "eplb_tables.pt"):
            digest.update(item.read_bytes())
    return digest.hexdigest()


def _resume_result(path: Path, identity: str, device_gap: str = "off") -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        result = load_json(path)
    except (ValueError, OSError):
        return None
    if (isinstance(result, dict) and result.get("run_identity") == identity and _matches_perf_acceptance(result)
            and _is_native_result(result)):
        try:
            _check_device_gap(result, device_gap)
        except ValueError:
            pass
        else:
            return result
    LOG.info("PERF", LOG.text("旧结果不匹配，重新测量  ", "Stale result, rerunning  ") + path.name)
    return None


def _run_perf_request(request: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(request)
    for key in ("model_dir", "workdir", "prepacked_dir", "artifacts_root", "snapshot_dir"):
        if kwargs[key] is not None:
            kwargs[key] = Path(kwargs[key])
    if "trace_root" in kwargs:
        kwargs["trace_root"] = Path(kwargs["trace_root"])
    return run_single_batch_perf(**kwargs)


def _cmd_perf(args: argparse.Namespace) -> int:
    config = _load_optional_config(args.config)
    paths = config.get("paths", {})
    perf = config.get("perf", {})
    device_gap = parse_device_gap(_option(args, perf, "device_gap", "off"))
    mdir = Path(args.model_dir or paths.get("model_dir") or default_model_dir()).resolve()
    wd = Path(args.workdir or paths.get("workdir") or default_workdir()).resolve()
    sdir_raw = args.serving_dir or paths.get("serving_dir")
    sdir = Path(sdir_raw).resolve() if sdir_raw else default_serving_dir(wd)
    bootstrap_python_paths(sdir)
    pp_dir = Path(args.prepacked_dir or (wd / "prepacked")).resolve()
    art_root = Path(args.artifacts_root or (wd / "artifacts")).resolve()
    device = str(args.device or config.get("hardware", {}).get("devices", "0,1,2,3,4,5,6,7"))
    parse_device_ids(device)
    cases = _perf_cases(args, perf)
    first = cases[0]
    profiles = dict.fromkeys((c.ep_mode, c.routing_mode, c.eplb) for c in cases)
    label = "-".join(f"ep{ep}_eplb{int(lb)}_{routing}" for ep, routing, lb in profiles)
    default_out = wd / "results" / f"perf_{label}_{first.engram_mode}_per_card"
    if device_gap != "off":
        default_out = default_out.with_name(f"{default_out.name}_gap_{device_gap}")
    out_dir = Path(args.output_dir or default_out).resolve()
    # A report may intentionally contain an unpaced B8-B32 sweep and a paced
    # B64-B256 sweep in the same directory. Each case file carries its own
    # policy and resume validation below rejects only a stale case, so there
    # is no directory-wide policy lock.
    if args.zero_engram and first.engram_storage != "device":
        raise ValueError("--zero-engram is only supported for synthetic device table benchmarks")
    LOG.detail("CONFIG", LOG.text(f"共 {len(cases)} 个性能用例，逐项核验输入和编译产物。",
                                  f"Checking inputs and compiled programs for {len(cases)} performance cases."))
    snapshots = {}
    if args.dataset_dir and (args.synthetic_kv or args.synthetic_weights or args.zero_engram):
        raise ValueError("Explicit dataset performance requires real inputs")
    if not args.synthetic_kv:
        if any(c.ep_mode != WORLD_SIZE for c in cases):
            shared = _snapshot_input(args, config, wd, mdir, perf_only=True)
            snapshots[False] = (shared, _dump_options(args, config))
        if any(c.ep_mode == WORLD_SIZE for c in cases):
            snapshots[True] = (_ep8_snapshot(args, config, wd), _ep8_dump_options(args, config))
        for snap, expected in snapshots.values():
            _check_existing_snapshot(snap, mdir, expected, performance=True)
            if not snapshot_ready(snap, require_trace=False):
                hint = "dump --ep8-perf" if expected.get("requests_per_rank") == EP8_SOURCE_REQUESTS else "dump"
                raise ValueError(LOG.text("KV 快照缺失或不完整  ", "Missing or incomplete KV snapshot  ")
                                 + f"{snap}  ·  {hint}")
    options = dict(
        device=device, model_dir=str(mdir), workdir=str(wd), prepacked_dir=str(pp_dir),
        artifacts_root=str(art_root),
        synthetic_kv=args.synthetic_kv, synthetic_weights=args.synthetic_weights,
        zero_engram=args.zero_engram, start_pos=args.start_pos,
        target_accept_rate=DEFAULT_TARGET_ACCEPT_RATE,
        hbm_gib_per_card=_option(args, config.get("hardware", {}), "hbm_gib_per_card", DEFAULT_HBM_GIB_PER_CARD),
        warmup=int(_option(args, perf, "warmup", 3)), rounds=int(_option(args, perf, "rounds", 10)),
    )
    if device_gap != "off":
        options["device_gap"] = device_gap
    if type(options["hbm_gib_per_card"]) is not int or options["hbm_gib_per_card"] <= 0:
        raise ValueError("hbm_gib_per_card must be a positive integer")
    if options["warmup"] < 0 or options["rounds"] <= 0:
        raise ValueError("warmup must be nonnegative and rounds must be positive")
    provenance = collect_environment_provenance(model_dir=mdir, workdir=wd, serving_dir=sdir)
    # A new generation can add another EP profile without changing this sweep's inputs.
    stable_root = logical_path(pp_dir)
    environment = {
        "checkpoint": checkpoint_identity(mdir),
        "shared": None if args.synthetic_weights else _file_identity(
            pp_dir / "shared_backbone", logical=stable_root / "shared_backbone",
        ),
        "build": suite_build_identity(),
        "version_mode": os.getenv("V41_EVAL_VERSION_MODE"),
        "versions": {k: v["requested"] for k, v in active_versions().items()},
        "suite": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")},
    }

    def fingerprint(fields):
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()

    environment_identity = fingerprint(environment)
    snapshot_ids = {path: _file_identity(path) for path, _ in snapshots.values()}
    routed = {}
    results = []
    for idx, case in enumerate(cases, 1):
        snap = None if args.synthetic_kv else snapshots[case.ep_mode == WORLD_SIZE][0]
        inputs = dict(environment, snapshot=snapshot_ids.get(snap))
        input_identity = fingerprint(inputs)
        profile = backing_topology(case.expert_topology).weight_profile
        if not args.synthetic_weights and profile not in routed:
            routed[profile] = _file_identity(pp_dir / "routed" / profile, logical=stable_root / "routed" / profile)
        artifact = art_root / case.artifact_case_key
        optimize = _option(args, perf, "optimize_host_orch", None)
        if not args.artifacts_root:
            import_site_program(artifact, case, optimize_host_orch=optimize)
        validate_artifact(artifact, case, optimize_host_orch=optimize)
        request = {**asdict(case), **options, "snapshot_dir": str(snap) if snap else None}
        if snap:
            expected = snapshots[case.ep_mode == WORLD_SIZE][1]
            if expected.get("dataset_dir"):
                request["dataset_dir"] = str(Path(expected["dataset_dir"]).resolve())
            else:
                request["custom_prompt_sha256"] = load_json(snap / "manifest.json")["dump_config"]["prompt_sha256"]
        key = {
            **inputs, "request": dict(request, prepacked_dir=str(stable_root)), "routed": routed.get(profile),
            "artifact": hashlib.sha256((artifact / "manifest.json").read_bytes()).hexdigest(),
        }
        identity = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        case_dir = out_dir / f"ep{case.ep_mode}"
        res_json = case_dir / f"gb{case.global_batch}.json"
        result = _resume_result(res_json, identity, device_gap) if args.resume else None
        if result is not None:
            LOG.info("PERF", f"[{idx}/{len(cases)}] " + LOG.text("复用已核验结果  ", "Verified cache hit  ")
                     + _perf_line(result))
            _show_device_row(result)
        else:
            LOG.info("PERF", f"[{idx}/{len(cases)}] " + LOG.text("启动测量  ", "Starting measurement  ")
                     + f"{_ep_label(asdict(case))}  ·  B{case.per_rank_batch} · GB{case.global_batch}")
            invocation = dict(request, trace_root=str(out_dir / "tasks"))
            if len(cases) == 1:
                result = _run_perf_request(invocation)
            else:
                case_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=case_dir) as tmp:
                    output = Path(tmp) / "result.json"
                    env = dict(os.environ)
                    if sdir:
                        env["PYPTO_SERVING"] = str(sdir)
                    subprocess.run([
                        sys.executable, str(Path(__file__).resolve()), "_perf_worker",
                        "--request", json.dumps(invocation), "--result-json", str(output),
                    ], check=True, env=env)
                    result = load_json(output)
            result.update(run_identity=identity, input_identity=input_identity, environment_identity=environment_identity,
                          environment=provenance, run_options=request)
            save_json(res_json, result)
            LOG.detail("REPORT", LOG.text("用例结果已写入  ", "Case saved  ") + str(res_json))
        results.append(result)

    save_json(out_dir / "perf_summary.json", {
        "results": [r for r in results if r.get("status") != "skipped_hbm"],
        "skipped": [r for r in results if r.get("status") == "skipped_hbm"],
    })
    if not args.no_report:
        generate_timestamped_report(
            out_dir, provenance=provenance, perf_results=results, command_line=_command_line(),
        )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    cfg_file = _load_optional_config(args.config)
    paths_cfg = cfg_file.get("paths", {})
    mdir = Path(args.model_dir or paths_cfg.get("model_dir") or default_model_dir()).resolve()
    wd = Path(args.workdir or paths_cfg.get("workdir") or default_workdir()).resolve()
    sdir_raw = args.serving_dir or paths_cfg.get("serving_dir")
    sdir = Path(sdir_raw).resolve() if sdir_raw else default_serving_dir(wd)

    LOG.info("REPORT", LOG.text("读取已保存的测量数据", "Reading saved measurements"))
    acc_data = _load_accuracy_source(args.accuracy) if args.accuracy is not None else None
    if args.accuracy_mode or args.snapshot_dir:
        if acc_data is None:
            raise ValueError("--accuracy-mode and --snapshot-dir require --accuracy")
        if args.snapshot_dir and args.accuracy_mode != "token":
            raise ValueError("Use --snapshot-dir with --accuracy-mode token to certify legacy measurements")
        acc_data = select_accuracy(acc_data, args.accuracy_mode, args.snapshot_dir, mdir)
    perf_data = _load_perf_dir(args.perf_dir) if args.perf_dir is not None else None
    cmp_data = _load_perf_dir(args.compare_perf_dir) if args.compare_perf_dir is not None else None
    if acc_data is None and perf_data is None:
        raise ValueError("Provide at least one of --accuracy or --perf-dir to generate a report.")

    out_dir = Path(args.output_dir or (wd / "reports")).resolve()
    prov = collect_environment_provenance(model_dir=mdir, workdir=wd, serving_dir=sdir)
    generate_timestamped_report(
        out_dir,
        provenance=prov,
        accuracy_result=acc_data,
        perf_results=perf_data,
        compare_perf_results=cmp_data,
        compare_label=args.compare_label,
        command_line=_command_line(),
        replay=True,
    )
    return 0 if acc_data is None or acc_data["passed"] else 1


def _cmd_run(args: argparse.Namespace) -> int:
    with ExitStack() as stack:
        return _run_with_weights(args, stack)


def _run_with_weights(args: argparse.Namespace, stack: ExitStack) -> int:
    """End-to-end orchestration: doctor -> prepare -> optional dump -> accuracy -> perf -> unified report."""
    cfg_file = _load_optional_config(args.config)
    paths_cfg = cfg_file.get("paths", {})
    hw_cfg = cfg_file.get("hardware", {})
    perf_cfg = cfg_file.get("perf", {})
    acc_cfg = cfg_file.get("accuracy", {})

    mdir = Path(args.model_dir or paths_cfg.get("model_dir") or default_model_dir()).resolve()
    wd = Path(args.workdir or paths_cfg.get("workdir") or default_workdir()).resolve()
    sdir_raw = args.serving_dir or paths_cfg.get("serving_dir")
    sdir = Path(sdir_raw).resolve() if sdir_raw else default_serving_dir(wd)
    device = str(args.device or hw_cfg.get("devices", "0,1,2,3,4,5,6,7"))
    snap_dir = _snapshot_input(args, cfg_file, wd, mdir, perf_only=args.skip_accuracy)
    dump = _dump_options(args, cfg_file)
    if not args.snapshot_dir and dump.get("question_only") and dump.get("sample_question"):
        snap_dir = question_snapshot_dir(wd, dump["sample_question"])
    if args.skip_perf and getattr(args, "device_gap", None) not in (None, "off"):
        raise ValueError("--device-gap requires performance replay")
    policy = "off" if args.skip_perf else parse_device_gap(_option(args, perf_cfg, "device_gap", "off"))
    cases = [] if args.skip_perf else _perf_cases(args, perf_cfg)
    prov = collect_environment_provenance(model_dir=mdir, workdir=wd, serving_dir=sdir)
    if not args.skip_accuracy:
        _check_accuracy_options(acc_cfg)
        engram_layout(args.engram_mode or acc_cfg.get("engram_mode", DEFAULT_ENGRAM_MODE))
    if cases and dump.get("question_only"):
        raise ValueError("Question-only mode requires --skip-perf")
    if args.skip_perf and args.skip_accuracy:
        raise ValueError("run requires at least one of accuracy or performance")
    if args.verify_steps is not None and (args.verify_steps <= 0 or args.skip_accuracy):
        raise ValueError("--verify-steps requires an accuracy run and a positive step count")
    shared_perf = any(c.ep_mode != WORLD_SIZE for c in cases)
    need_shared = not args.skip_accuracy or shared_perf
    need_ep8 = any(c.ep_mode == WORLD_SIZE for c in cases)
    t = LOG.text
    LOG.banner(t("整网评测计划", "End-to-end evaluation plan"), {
        t("工作目录", "Working directory"): str(wd),
        t("设备", "Devices"): device, t("精度", "Accuracy"): t("跳过", "Skipped") if args.skip_accuracy else "EP8 · EPLB OFF",
        t("性能用例", "Performance cases"): len(cases),
    })
    stages = []
    if not args.skip_prepare:
        stages.append(t("离线准备", "Prepare"))
    if args.dump_if_missing:
        stages.append(t("按需采集快照", "Capture snapshot if needed"))
    if cases:
        LOG.detail("CONFIG", t(
            f"性能测试  ·  128K  ·  DSpark K={DSPARK_SPEC_TOKENS}  ·  每步平均接受 {DEFAULT_TARGET_ACCEPT_RATE} 个 token",
            f"Performance  ·  128K  ·  DSpark K={DSPARK_SPEC_TOKENS}  ·  {DEFAULT_TARGET_ACCEPT_RATE} accepted tokens per step",
        ))
    if not args.skip_accuracy:
        stages.append(t("精度校验", "Accuracy"))
    if cases:
        stages.append(t("性能测试", "Performance"))
    stages.append(t("生成报告", "Report"))
    LOG.detail("RUN", "  →  ".join(stages))
    if need_shared:
        LOG.info("ASSETS", t("精度或等效 EP 快照  ", "Accuracy or equivalent EP snapshot  ") + str(snap_dir))
        _check_existing_snapshot(snap_dir, mdir, dump, performance=shared_perf, accuracy=not args.skip_accuracy,
                                 token_reference=(args.accuracy_mode or acc_cfg.get("mode")) == "token")
    if need_ep8:
        ep8_dir = _ep8_snapshot(args, cfg_file, wd)
        if ep8_dir == snap_dir:
            raise ValueError("Use a separate EP8 performance snapshot directory")
        ep8_dump = _ep8_dump_options(args, cfg_file)
        _check_existing_snapshot(ep8_dir, mdir, ep8_dump, performance=True)
        LOG.info("ASSETS", t("原生 EP8 性能快照（每卡 8 条不同请求）  ",
                            "Native EP8 performance snapshot (8 distinct requests per card)  ") + str(ep8_dir))
    if args.verify_steps and (snap_dir / "manifest.json").is_file():
        recorded = load_json(snap_dir / "manifest.json").get("verify_steps", 0)
        if args.verify_steps > recorded:
            raise ValueError("Snapshot has too few reference steps. Select a fresh --snapshot-dir.")
    if not args.skip_prepare:
        prep = argparse.Namespace(
            **vars(args), artifacts_root=None, skip_prepack=False, skip_compile=False,
            include_eplb_off=False, serving_precompile=False, prebuild_l2=True, warm_cache=False, force=False,
        )
        _cmd_prepare(prep, readers=stack)
        args.prepacked_dir = prep.prepacked_dir
    else:
        args.prepacked_dir = stack.enter_context(read_weights(cache_path(args, paths_cfg, mdir, wd)))

    def ensure_snapshot(path, expected, *, dedicated):
        require_trace = not dedicated and not args.skip_accuracy
        if not snapshot_ready(path, require_trace=require_trace):
            if not args.dump_if_missing:
                raise FileNotFoundError(t("KV 快照缺失或不完整，可用 --dump-if-missing 生成  ",
                                          "Missing or incomplete KV snapshot. Use --dump-if-missing  ") + str(path))
            flags = ["--output-dir", str(public_cache.private_output(path)), "-d", device]
            if args.engram_mode:
                flags.extend(["--engram-mode", args.engram_mode])
            if expected.get("dataset_dir"):
                flags.extend(["--dataset-dir", str(Path(expected["dataset_dir"]).resolve())])
            if dedicated:
                flags.append("--ep8-perf")
                if expected.get("prompts_file"):
                    flags.extend(["--ep8-prompts-file", str(expected["prompts_file"])])
            else:
                if args.prompts_file:
                    flags.extend(["--prompts-file", str(args.prompts_file.resolve())])
                if args.question_only:
                    flags.append("--question-only")
                if args.verify_steps is not None:
                    flags.extend(["--verify-steps", str(args.verify_steps)])
            _run_dump_worker(args, mdir, wd, sdir, flags)
            if not snapshot_ready(path, require_trace=require_trace):
                if (path / "_prefill_ckpt" / "ckpt_meta.pt").is_file():
                    LOG.info("PREFILL", t("进度已保存，重复本次命令即可继续。", "Paused at checkpoint. Repeat this command to resume."))
                    return False
                raise RuntimeError("Serving worker finished without a complete snapshot or resumable checkpoint")
            _check_existing_snapshot(path, mdir, expected, performance=dedicated or shared_perf)
        LOG.info("ASSETS", t("已确认评测快照可用  ", "Evaluation snapshot available  ") + str(path))
        return True

    if need_shared and not ensure_snapshot(snap_dir, dump, dedicated=False):
        return 0
    if need_ep8 and not ensure_snapshot(ep8_dir, ep8_dump, dedicated=True):
        return 0
    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = "run_resume" if args.resume else f"run_{ts_tag}"
    if policy != "off":
        name += f"_gap_{policy}"
    run_out_dir = Path(args.output_dir or (wd / "reports" / name)).resolve()
    run_out_dir.mkdir(parents=True, exist_ok=True)
    acc_res = None
    if not args.skip_accuracy:
        LOG.detail("RUN", t("进入精度阶段，使用真实权重和自然接受策略。",
                            "Starting accuracy checks with real weights and natural acceptance."))
        acc_res = run_accuracy_eval(
            snapshot_dir=snap_dir, device=device, model_dir=mdir, workdir=wd, request_config=dump,
            output_dir=run_out_dir / "accuracy", prepacked_dir=args.prepacked_dir,
            lm_head_tp=acc_cfg.get("lm_head_tp"), engram_mode=args.engram_mode or acc_cfg.get("engram_mode"),
            max_steps=args.verify_steps if args.verify_steps is not None else acc_cfg.get("max_steps"),
            accuracy_mode=args.accuracy_mode or acc_cfg.get("mode", "strict"),
            conf_atol=float(acc_cfg.get("conf_atol", 1e-4)),
            emit_report=False,
        )

    perf_res = None
    if not args.skip_perf:
        LOG.detail("RUN", t(f"进入性能阶段，准备 {len(cases)} 个用例。", f"Starting the performance sweep with {len(cases)} cases."))
        perf_out = run_out_dir / "perf"
        perf_ns = argparse.Namespace(
            **vars(args), artifacts_root=None, synthetic_weights=False,
            synthetic_kv=False, zero_engram=False, start_pos=PERF_CONTEXT_TOKENS, no_report=True,
        )
        perf_ns.snapshot_dir = snap_dir
        perf_ns.output_dir = perf_out
        _cmd_perf(perf_ns)
        summary = load_json(perf_out / "perf_summary.json")
        perf_res = summary["results"] + summary.get("skipped", [])

    generate_timestamped_report(
        run_out_dir, provenance=prov, accuracy_result=acc_res, perf_results=perf_res,
        command_line=_command_line(), timestamp_tag=ts_tag,
    )
    return 0 if (acc_res is None or acc_res["passed"]) else 1


def _cmd_compile_worker(args: argparse.Namespace) -> int:
    cfg = EvalCaseConfig(
        ep_mode=args.ep_mode,
        eplb=args.eplb,
        global_batch=args.global_batch,
        routing_mode=args.routing_mode,
        accept_control=args.accept_control,
        lm_head_tp=args.lm_head_tp,
        weight_bank_size=args.weight_bank_size,
        draft_weight_bank_size=args.draft_weight_bank_size,
        engram_mode=args.engram_mode,
        packed_routed_weights=args.packed_routed_weights,
        enable_chip_swimlane=args.enable_chip_swimlane,
        eplb_max_replicas=args.eplb_max_replicas,
    )
    # The prepare command launches this handler in a fresh process. Reapply
    # the A5 text-only compiler bridge here because parent-process monkey
    # patches do not cross the subprocess boundary.
    with a5_text_only_assertions():
        compile_single_in_process(
            cfg,
            Path(args.artifacts_root).resolve() / cfg.artifact_case_key,
            prebuild_l2=args.prebuild_l2,
            optimize_host_orch=args.optimize_host_orch,
        )
    return 0


def _cmd_perf_worker(args: argparse.Namespace) -> int:
    save_json(args.result_json, _run_perf_request(json.loads(args.request)))
    return 0


def _add_case_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ep-mode", metavar="EP[,EP...]",
                        help=LOG.text("性能默认仅测等效 EP64。可选 8、16、32、64，逗号分隔或 all。",
                                      "Performance defaults to equivalent EP64 only. Select 8, 16, 32, 64 or all."))
    batches = ",".join(map(str, DEFAULT_PER_RANK_BATCHES))
    parser.add_argument("--batches", help=LOG.text(f"每张物理卡的请求数，默认 {batches}",
                                                  f"Requests per physical card (default {batches})"))
    parser.add_argument("--eplb", action=argparse.BooleanOptionalAction, help=LOG.text(
        "性能默认启用静态 EPLB。等效 EP64 每卡目标/草稿槽位为 7/3，关闭后为 6/2。",
        "Performance defaults to static EPLB. Equivalent EP64 uses 7 target and 3 draft slots per card (6 and 2 with --no-eplb).",
    ))
    parser.add_argument("--routing-mode", choices=["real", "balanced"])
    parser.add_argument("--accept-control", action="store_true", default=None,
                        help=LOG.text("性能测试固定启用接受数控制", "Acceptance control is always enabled for performance"))
    parser.add_argument("--target-accept-rate", type=float, choices=[DEFAULT_TARGET_ACCEPT_RATE], help=LOG.text(
        f"性能测试每步每请求平均接受 {DEFAULT_TARGET_ACCEPT_RATE} 个 token",
        f"Performance uses {DEFAULT_TARGET_ACCEPT_RATE} accepted tokens per request per step",
    ))
    parser.add_argument("--lm-head-tp", type=int, choices=[1, 2, 4, 8])
    parser.add_argument("--weight-bank-size", type=int, choices=[1, 40])
    parser.add_argument("--draft-weight-bank-size", type=int, choices=[1, 3])
    parser.add_argument("--engram-mode", choices=ENGRAM_MODES)
    parser.add_argument("--packed-routed-weights", action=argparse.BooleanOptionalAction)
    parser.add_argument("--eplb-max-replicas", type=int)
    parser.add_argument("--enable-chip-swimlane", type=int, choices=range(5), help=LOG.text(
        "性能测试使用 0，双遍采集仅可用于离线编译。", "Use 0 for performance. Two-pass capture is for offline preparation only.",
    ))


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    add_display_args(common, zh=LOG.lang == "zh")
    common.add_argument("--lang", choices=("zh", "en"), help=LOG.text("终端与报告语言，默认中文", "Terminal and report language (default zh)"))
    common.add_argument("--log-dir", type=Path, help=LOG.text("终端日志目录（UTF-8）", "UTF-8 transcript directory"))
    common.add_argument("--log-file", type=Path, help=LOG.text("指定新日志文件的完整路径", "Exact path for a new UTF-8 transcript"))
    common.add_argument("--show-sample", action=argparse.BooleanOptionalAction,
                        help=LOG.text("允许展示自定义问题与模型续写，--no-show-sample 关闭全部示例", "Allow custom prompt/output excerpts, or suppress all with --no-show-sample"))
    add_version_args(common)
    parser = argparse.ArgumentParser(
        prog="eval.py", parents=[common], allow_abbrev=False,
        description=LOG.text("DeepSeek V4.1 Flash 128K DSpark 精度与性能评测（8 张 Ascend A5）",
                             "DeepSeek V4.1 Flash 128K DSpark accuracy and performance evaluation on 8 Ascend A5s"),
    )
    sub = parser.add_subparsers(dest="command", required=True,
                                metavar="{doctor,init-config,sync,prepare,dump,accuracy,perf,report,run}")

    p_sync = sub.add_parser("sync", parents=[common], allow_abbrev=False,
                            help=LOG.text("将指定提交检出到独立的源码目录", "Fetch missing pinned sources into isolated directories"))
    for name in ("config", "workdir", "serving-dir"):
        p_sync.add_argument("--" + name, type=Path)
    p_sync.set_defaults(func=_cmd_sync)

    # doctor
    p_doc = sub.add_parser("doctor", parents=[common], allow_abbrev=False, help=LOG.text("核验工具链、权重和快照，可选 CPU 自检", "Inspect toolchain versions, disk assets, and optionally run CPU self-tests"))
    p_doc.add_argument("--config", type=Path, default=None)
    p_doc.add_argument("--model-dir", type=Path, default=None)
    p_doc.add_argument("--workdir", type=Path, default=None)
    p_doc.add_argument("--serving-dir", type=Path, default=None)
    p_doc.add_argument("--self-test", action="store_true", help=LOG.text("运行 15 项 CPU 自检，无需占卡", "Run all 15 CPU self-tests (zero NPU needed)"))
    p_doc.set_defaults(func=_cmd_doctor)

    # init-config
    p_init = sub.add_parser("init-config", parents=[common], allow_abbrev=False, help=LOG.text("生成可编辑的 JSON 配置", "Write a clean, human-editable JSON configuration template"))
    p_init.add_argument("-o", "--output", type=Path, default=Path("eval_config.json"))
    p_init.add_argument("--model-dir", type=Path, default=None)
    p_init.add_argument("--workdir", type=Path, default=None)
    p_init.add_argument("--serving-dir", type=Path, default=None)
    p_init.set_defaults(func=_cmd_init_config)

    # prepare
    p_prep = sub.add_parser("prepare", parents=[common], allow_abbrev=False, help=LOG.text("在 CPU 上打包权重、编译并预构建 A5 程序", "Offline CPU prep: prepack real weights + compile & L2-prebuild A5 programs"))
    p_prep.add_argument("--config", type=Path, default=None)
    p_prep.add_argument("--model-dir", type=Path, default=None)
    p_prep.add_argument("--workdir", type=Path, default=None)
    p_prep.add_argument("--serving-dir", type=Path, default=None)
    p_prep.add_argument("--prepacked-dir", type=Path, default=None)
    p_prep.add_argument("--artifacts-root", type=Path, default=None)
    _add_case_options(p_prep)
    p_prep.add_argument("--include-eplb-off", action="store_true", help=LOG.text("同时准备关闭 EPLB 的对照组", "Also prepack/compile EPLB OFF toggle cases"))
    p_prep.add_argument("--skip-prepack", action="store_true")
    p_prep.add_argument("--skip-compile", action="store_true")
    p_prep.add_argument("--skip-accuracy", action="store_true")
    p_prep.add_argument("--skip-perf", action="store_true")
    p_prep.add_argument("--serving-precompile", action="store_true", help=LOG.text("同时离线编译 pypto-serving 程序", "Also CPU-precompile pypto-serving programs"))
    p_prep.add_argument("--question-only", action="store_true", help=LOG.text(
        "用 --serving-precompile 编译短问答的预填充程序。",
        "Select direct-chat prefill for --serving-precompile.",
    ))
    p_prep.add_argument("--warm-cache", action="store_true", help=LOG.text("将权重和快照预读到主机页缓存", "Sequentially pre-warm OS page cache on CPU before time-capped NPU jobs"))
    p_prep.add_argument("--snapshot-dir", type=Path, default=None, help=LOG.text("为 --warm-cache 指定需要预热的快照目录", "Optional snapshot dir to include when --warm-cache is set"))
    p_prep.add_argument("--prebuild-l2", action=argparse.BooleanOptionalAction, default=True)
    p_prep.add_argument("--optimize-host-orch", action=argparse.BooleanOptionalAction, default=None)
    p_prep.add_argument("--force", action="store_true")
    p_prep.set_defaults(func=_cmd_prepare)

    # dump
    p_dump = sub.add_parser("dump", parents=[common], allow_abbrev=False, help=LOG.text("采集 pypto-serving 六个 KV 池及参考轨迹", "Dump real mid-inference 6-pool KV cache & reference trace from pypto-serving"))
    p_dump.add_argument("--config", type=Path, default=None)
    p_dump.add_argument("--model-dir", type=Path, default=None)
    p_dump.add_argument("--workdir", type=Path, default=None)
    p_dump.add_argument("--serving-dir", type=Path, default=None)
    p_dump.add_argument("--prepacked-dir", type=Path, default=None)
    p_dump.add_argument("--prebuilt-dir", type=Path, default=None)
    p_dump.add_argument("--precompile-only", action="store_true")
    p_dump.add_argument("--ep8-perf", action="store_true", help=LOG.text(
        "单独采集原生 EP8 性能快照，每卡 8 条不同请求。",
        "Capture the dedicated native EP8 performance snapshot with eight requests per card.",
    ))
    p_dump.add_argument("--sample-question", nargs="?", const=DEFAULT_SAMPLE_QUESTION,
                        help=LOG.text("给首个请求追加问题，保持输入长度不变", "End request 0 with a question while preserving the prompt length"))
    question_only_help = LOG.text("仅使用问题和聊天模板，按实际长度预填充。仅用于精度验证。",
                                  "Use only the question and chat template at their actual length for accuracy.")
    p_dump.add_argument("--question-only", action="store_true", default=None, help=question_only_help)
    p_dump.add_argument("--output-dir", type=Path, default=None)
    p_dump.add_argument("-d", "--device", type=str, default=None)
    p_dump.add_argument("--prompt-tokens", type=int, default=None)
    p_dump.add_argument("--prefill-chunk-tokens", type=int, default=None)
    p_dump.add_argument("--requests-per-rank", type=int, default=None)
    p_dump.add_argument("--warmup-steps", type=int, default=None)
    p_dump.add_argument("--last-prompt-token", action="store_true",
                        help="Keep the final prompt ID as the decode input for natural EP8 answer checks")
    p_dump.add_argument("--verify-steps", type=int, default=None)
    p_dump.add_argument("--lm-head-tp", type=int, choices=[1, 2, 4, 8], default=None)
    p_dump.add_argument("--engram-mode", choices=ENGRAM_MODES, default=None)
    p_dump.add_argument("--temperature", type=float, default=None)
    p_dump.add_argument("--top-p", type=float, default=None)
    p_dump.add_argument("--seed", type=int, default=None)
    p_dump.add_argument("--prompts-file", type=Path, help=LOG.text("UTF-8 请求文件，每行一个问题。",
                                                                 "UTF-8 file with one question per line."))
    p_dump.add_argument("--resumable", action=argparse.BooleanOptionalAction, default=None)
    p_dump.add_argument("--max-wall-sec", type=float, default=None)
    p_dump.set_defaults(func=_cmd_dump)

    # accuracy
    p_acc = sub.add_parser("accuracy", parents=[common], allow_abbrev=False, help=LOG.text("使用原生 EP8、关闭 EPLB 验证独立解码精度", "Verify standalone pypto-lib DSpark continuation (EP8, EPLB OFF)"))
    p_acc.add_argument("--config", type=Path, default=None)
    p_acc.add_argument("--question-only", action="store_true", default=None, help=question_only_help)
    p_acc.add_argument("--snapshot-dir", type=Path, default=None)
    p_acc.add_argument("--model-dir", type=Path, default=None)
    p_acc.add_argument("--serving-dir", type=Path)
    p_acc.add_argument("--workdir", type=Path, default=None)
    p_acc.add_argument("--prepacked-dir", type=Path, default=None)
    p_acc.add_argument("--artifacts-root", type=Path, default=None)
    p_acc.add_argument("--artifact-dir", type=Path, default=None)
    p_acc.add_argument("--output-dir", type=Path, default=None)
    p_acc.add_argument("-d", "--device", type=str, default=None)
    p_acc.add_argument("--lm-head-tp", type=int, choices=[1, 2, 4, 8], default=None)
    p_acc.add_argument("--engram-mode", choices=ENGRAM_MODES, default=None)
    p_acc.add_argument("--max-steps", type=int, default=None)
    p_acc.add_argument("--conf-atol", type=float, default=None)
    p_acc.add_argument("--no-report", action="store_true")
    p_acc.add_argument("--host-trace", action="store_true", help="Retain a full Simpler Host trace in the output directory")
    p_acc.set_defaults(func=_cmd_accuracy)

    # perf
    p_perf = sub.add_parser("perf", parents=[common], allow_abbrev=False, help=LOG.text(
        "测试 128K 解码性能（默认仅测等效 EP64，每卡 8 至 256 条请求）",
        "Benchmark 128K decode (default equivalent EP64 only, 8 to 256 requests per card)",
    ))
    p_perf.add_argument("--config", type=Path, default=None)
    _add_case_options(p_perf)
    p_perf.add_argument("--optimize-host-orch", action=argparse.BooleanOptionalAction)
    hbm_help = LOG.text("单卡显存预算（GiB），默认 96。超出预算的用例在分配前跳过。",
                        "HBM budget in GiB per card (default 96). Skip oversized cases before allocation.")
    p_perf.add_argument("--hbm-gib-per-card", type=int, help=hbm_help)
    p_perf.add_argument("--warmup", type=int, default=None)
    p_perf.add_argument("--rounds", type=int, default=None)
    p_perf.add_argument("--snapshot-dir", type=Path, default=None)
    p_perf.add_argument("--synthetic-kv", action="store_true")
    p_perf.add_argument("--synthetic-weights", action="store_true")
    p_perf.add_argument("--zero-engram", action="store_true")
    p_perf.add_argument("--start-pos", type=int, default=PERF_CONTEXT_TOKENS)
    p_perf.add_argument("--artifacts-root", type=Path, default=None)
    p_perf.add_argument("--model-dir", type=Path, default=None)
    p_perf.add_argument("--serving-dir", type=Path)
    p_perf.add_argument("--prepacked-dir", type=Path, default=None)
    p_perf.add_argument("--workdir", type=Path, default=None)
    p_perf.add_argument("--output-dir", type=Path, default=None)
    p_perf.add_argument("--resume", action="store_true")
    p_perf.add_argument("--no-report", action="store_true")
    p_perf.add_argument("-d", "--device", type=str, default=None)
    p_perf.set_defaults(func=_cmd_perf)

    # report
    p_rep = sub.add_parser("report", parents=[common], allow_abbrev=False, help=LOG.text("合并已有结果并生成带时间戳的 Markdown、JSON 和 CSV", "Generate unified timestamped Markdown + JSON + CSV report"))
    p_rep.add_argument("--config", type=Path, default=None)
    p_rep.add_argument("--snapshot-dir", type=Path, help=LOG.text(
        "用原始参考轨迹核算旧版精度记录的 token 一致性", "Original snapshot for certifying legacy token results"))
    p_rep.add_argument("--accuracy", type=Path, default=None, help=LOG.text("精度结果目录或 accuracy_result.json 路径", "Path to accuracy result dir or accuracy_result.json"))
    p_rep.add_argument("--perf-dir", type=Path, default=None, help=LOG.text("性能结果目录（包含 gb*.json）", "Primary performance results directory (containing gb*.json)"))
    p_rep.add_argument("--compare-perf-dir", type=Path, default=None, help=LOG.text("对照组性能结果目录", "Optional comparison perf directory"))
    p_rep.add_argument("--compare-label", type=str, default="Comparison Baseline")
    p_rep.add_argument("--output-dir", type=Path, default=None)
    p_rep.add_argument("--model-dir", type=Path, default=None)
    p_rep.add_argument("--workdir", type=Path, default=None)
    p_rep.add_argument("--serving-dir", type=Path, default=None)
    p_rep.set_defaults(func=_cmd_report)

    # run
    p_run = sub.add_parser("run", parents=[common], allow_abbrev=False, help=LOG.text("一键运行精度、性能评测并生成报告", "One-command end-to-end accuracy + performance evaluation + unified report"))
    for command in (p_acc, p_rep, p_run):
        command.add_argument("--accuracy-mode", choices=("strict", "token"), help=LOG.text(
            "strict 逐步核验，token 只判定各请求前 64 个有效输出 ID。报告默认沿用记录中的判据。",
            "Strict step checks or the first 64 accepted IDs per request. Reports inherit the recorded mode."))
    p_run.add_argument("--hbm-gib-per-card", type=int, help=hbm_help)
    p_run.add_argument("--config", type=Path, default=None)
    p_run.add_argument("--model-dir", type=Path, default=None)
    p_run.add_argument("--workdir", type=Path, default=None)
    p_run.add_argument("--prepacked-dir", type=Path, default=None)
    p_run.add_argument("--serving-dir", type=Path, default=None)
    p_run.add_argument("--snapshot-dir", type=Path, default=None)
    p_run.add_argument("--prompts-file", type=Path, help=LOG.text("采集或核对快照的 UTF-8 请求文件，每行一个问题。",
                                                                "Capture or check the snapshot against a UTF-8 file of questions."))
    p_run.add_argument("--verify-steps", type=int, help=LOG.text("参考轨迹和精度校验的解码步数。",
                                                                 "Decode steps for the reference trace and accuracy replay."))
    p_run.add_argument("--question-only", action="store_true", default=None, help=question_only_help)
    p_run.add_argument("--sample-question", nargs="?", const=DEFAULT_SAMPLE_QUESTION,
                        help=LOG.text("给首个请求追加问题，保持输入长度不变", "End request 0 with a question while preserving the prompt length"))
    p_run.add_argument("--output-dir", type=Path, default=None)
    p_run.add_argument("-d", "--device", type=str, default=None)
    _add_case_options(p_run)
    p_run.add_argument("--warmup", type=int)
    p_run.add_argument("--rounds", type=int)
    p_run.add_argument("--optimize-host-orch", action=argparse.BooleanOptionalAction, default=None)
    p_run.add_argument("--skip-prepare", action="store_true")
    p_run.add_argument("--skip-accuracy", action="store_true")
    p_run.add_argument("--skip-perf", action="store_true")
    p_run.add_argument("--dump-if-missing", action="store_true")
    p_run.add_argument("--resume", action="store_true")
    for command in (p_perf, p_run):
        command.add_argument("--device-gap", nargs="?", const="auto", type=parse_device_gap, metavar="auto|off|MS",
                             help=LOG.text("按每卡批量调整提交间隔，或在上一步返回后等待指定毫秒数（默认关闭）",
                                           "Pace replay by per-card batch, or wait MS after each result (default off)"))
    for command in (p_init, p_doc, p_prep, p_dump, p_acc, p_perf, p_run):
        command.add_argument("--weight-cache-dir", type=Path, help=LOG.text(
            "按 checkpoint 指纹共享的权重缓存根目录", "Shared weight cache root, indexed by checkpoint fingerprint",
        ))
    for command in (p_prep, p_dump, p_perf, p_run):
        command.add_argument("--ep8-snapshot-dir", type=Path, help=LOG.text(
            "原生 EP8 性能快照目录", "Independent native EP8 performance snapshot directory",
        ))
    for command in (p_init, p_doc, p_prep, p_dump, p_acc, p_perf, p_run):
        command.add_argument("--dataset-dir", type=Path, help="Override the directory for the locked natural prompts")
    for command in (p_acc, p_perf):
        command.add_argument("--prompts-file", type=Path, help="Recheck an explicit custom capture against its questions")
        command.add_argument("--sample-question", nargs="?", const=DEFAULT_SAMPLE_QUESTION)
    for command in (p_dump, p_perf, p_run):
        command.add_argument("--ep8-prompts-file", type=Path, help=LOG.text(
            "原生 EP8 性能专用的 64 条问题，每行一条。", "64 distinct native EP8 questions, one per line.",
        ))
    p_run.set_defaults(func=_cmd_run)

    # Hidden internal subprocess workers
    p_cw = sub.add_parser("_compile_worker")
    p_cw.add_argument("--artifacts-root", type=Path, required=True)
    p_cw.add_argument("--ep-mode", type=int, choices=SUPPORTED_EP_MODES, required=True)
    p_cw.add_argument("--eplb", action=argparse.BooleanOptionalAction, required=True)
    p_cw.add_argument("--global-batch", type=int, required=True)
    p_cw.add_argument("--routing-mode", choices=["real", "balanced"], default="real")
    p_cw.add_argument("--accept-control", action=argparse.BooleanOptionalAction, default=False)
    p_cw.add_argument("--lm-head-tp", type=int, choices=[1, 2, 4, 8], default=1)
    p_cw.add_argument("--weight-bank-size", type=int, choices=[1, 40], default=40)
    p_cw.add_argument("--draft-weight-bank-size", type=int, choices=[1, 3], default=3)
    p_cw.add_argument("--engram-mode", choices=ENGRAM_MODES, default=DEFAULT_ENGRAM_MODE)
    p_cw.add_argument("--packed-routed-weights", action=argparse.BooleanOptionalAction, default=True)
    p_cw.add_argument("--enable-chip-swimlane", type=int, choices=range(5), default=0)
    p_cw.add_argument("--eplb-max-replicas", type=int, default=8)
    p_cw.add_argument("--prebuild-l2", action=argparse.BooleanOptionalAction, default=True)
    p_cw.add_argument("--optimize-host-orch", action=argparse.BooleanOptionalAction, default=True)
    # Version and checkout arguments are supplied by compile_single_in_process
    # after the parent has verified the source lock.
    add_version_args(p_cw)
    p_cw.add_argument("--serving-dir", type=Path, default=argparse.SUPPRESS)
    p_cw.set_defaults(func=_cmd_compile_worker)

    p_pw = sub.add_parser("_perf_worker")
    p_pw.add_argument("--request", required=True)
    p_pw.add_argument("--result-json", type=Path, required=True)
    p_pw.set_defaults(func=_cmd_perf_worker)

    return parser


def _command_line() -> str:
    """Do not copy custom question text into reproduction commands."""
    args = list(sys.argv)
    private = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    private.add_argument("--sample-question", nargs="?", action="append", default=[])
    questions = private.parse_known_args(args[1:])[0].sample_question
    for i, arg in enumerate(args):
        key, sep, _ = arg.partition("=")
        if key in ("--prompts-file", "--ep8-prompts-file"):
            if sep:
                args[i] = key + "=<redacted>"
            elif i + 1 < len(args):
                args[i + 1] = "<redacted>"
        if arg.startswith("--sample-question="):
            args[i] = "--sample-question=<redacted>"
        if arg == "--sample-question" and i + 1 < len(args) and args[i + 1] in questions:
            args[i + 1] = "<redacted>"
    return shlex.join(["python3", *args])


def _cmd_sync(args: argparse.Namespace) -> int:
    config = _load_optional_config(args.config)
    wd = Path(args.workdir or config.get("paths", {}).get("workdir") or default_workdir()).resolve()
    path = sources_dir(wd) / "resolved.json"
    save_json(path, active_versions())
    LOG.info("RESULT", LOG.text("源码已就绪，版本清单", "Sources ready. Revision manifest") + f"  {path}")
    LOG.info("SETUP", LOG.text("新源码需按安装指南构建，再用 doctor 验证环境。",
                               "Build fresh source checkouts per the installation guide, then run doctor."))
    return 0


def main(argv: list[str] | None = None) -> int:
    started = LOG._t0
    # Select help text before argparse handles --help.
    early = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    early.add_argument("--lang", choices=("zh", "en"))
    language = early.parse_known_args(argv)[0].lang
    if language:
        os.environ["V41_EVAL_LANG"] = language
    args = build_parser().parse_args(argv)
    config = _load_optional_config(getattr(args, "config", None))
    lang = getattr(args, "lang", None) or os.environ.get("V41_EVAL_LANG") or config.get("lang", "zh")
    if lang not in ("zh", "en"):
        raise ValueError("lang must be zh or en")
    os.environ["V41_EVAL_LANG"] = lang
    verbosity = getattr(args, "verbosity", None) or os.environ.get("V41_EVAL_VERBOSITY") or config.get("verbosity", "verbose")
    if verbosity not in ("verbose", "compact"):
        raise ValueError(LOG.text("verbosity 需为 verbose 或 compact", "Expected verbose or compact for verbosity"))
    os.environ["V41_EVAL_VERBOSITY"] = verbosity
    show = _option(args, config, "show_sample", None)
    if show is not None and (hasattr(args, "show_sample") or "V41_EVAL_SHOW_SAMPLE" not in os.environ):
        if not isinstance(show, bool):
            raise ValueError("show_sample must be a boolean or null")
        os.environ["V41_EVAL_SHOW_SAMPLE"] = str(int(show))
    for key in ("PYPTO_V41_DECODE_BATCH", "PYPTO_V41_EPLB", "PYPTO_V41_ACCEPT_CONTROL"):
        os.environ.pop(key, None)
    worker = args.command.startswith("_") or bool(active_versions())
    if not worker:
        LOG.banner("DeepSeek V4.1 Flash  ·  DSpark", {
            LOG.text("任务", "Command"): args.command,
            LOG.text("语言", "Language"): LOG.text("中文", "English"),
            LOG.text("显示", "Display"): (LOG.text("详细进度 · 逐行输出", "Verbose · scrolling") if LOG.verbose
                                          else LOG.text("精简进度", "Compact")),
        })
    if not worker:
        if args.command == "report":
            LOG.detail("REPORT", LOG.text("本次只读取已有结果。时间戳为报告生成时间，无需占卡。",
                                          "Reading saved results only. Log timestamps belong to this report run. No devices requested."))
        if getattr(args, "config", None):
            LOG.detail("CONFIG", LOG.text("配置已读取  ", "Configuration loaded  ") + str(args.config.resolve()))
        LOG.detail("ENV", f"Python {platform.python_version()}  ·  PyTorch {torch.__version__}  ·  {platform.machine()}")
    if args.command not in ("init-config", "report"):
        configure_versions(args, config, quiet=worker)
        if not worker and args.command not in ("sync", "report"):
            LOG.info("ENV", LOG.text("已设置源码搜索路径  ·  工作目录 ", "Sources configured  ·  work directory ")
                     + str(Path(getattr(args, "workdir", None) or config.get("paths", {}).get("workdir")
                                or default_workdir()).resolve()))
    records = active_versions()
    pair = records.get("pypto", {}).get("actual"), records.get("simpler", {}).get("native_commit")
    with ExitStack() as stack:
        if (pair in LEGACY_ALIGNMENT_PAIRS or pair in TEXT_ONLY_PAIRS
                or (pair[1] and os.getenv("V41_EVAL_VERSION_MODE") == "latest")):
            stack.enter_context(a5_text_only_assertions())
        if pair in LEGACY_ALIGNMENT_PAIRS:
            stack.enter_context(a5_kernel_alignment())
        if args.command in ("accuracy", "perf", "run", "_perf_worker"):
            from scripts.v41_runtime import registered_orchestration

            stack.enter_context(registered_orchestration())
        if pair in WORKER_CAPACITY_PAIRS:
            stack.enter_context(worker_capacity_at_init())
        if (args.command in ("doctor", "accuracy", "perf", "dump")
                and not getattr(args, "synthetic_weights", False) and not getattr(args, "precompile_only", False)):
            paths = config.get("paths", {})
            mdir = Path(args.model_dir or paths.get("model_dir") or default_model_dir()).resolve()
            wd = Path(args.workdir or paths.get("workdir") or default_workdir()).resolve()
            args.prepacked_dir = stack.enter_context(read_weights(cache_path(args, paths, mdir, wd)))
        rc = int(args.func(args))
    if not worker and not rc:
        LOG.detail("RESULT", LOG.text("命令已结束", "Command finished") + f"  ·  {args.command}"
                   + "  ·  " + fmt_duration(time.perf_counter() - started))
    return rc


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            LOG.info("ERROR", LOG.text(f"子任务失败，退出码 {exc.returncode}，详情见上方日志。",
                                       f"Worker exited with code {exc.returncode}. See details above."))
        else:
            LOG.info("ERROR", str(exc))
        raise SystemExit(1) from None
