# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Configuration, live progress telemetry, real weights, Engram, and KV-cache I/O for V4.1 DSpark eval."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import ctypes
import ctypes.util
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import threading
import time
from typing import Any
import unicodedata
import warnings
import zlib

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Constants & Portable Environment Discovery
# ---------------------------------------------------------------------------

SITE_MODELS = Path("/data/disk2/models")
WORLD_SIZE = 8
DSPARK_SPEC_TOKENS = 3
DECODE_SEQ = DSPARK_SPEC_TOKENS + 1  # 4
SUPPORTED_EP_MODES = (8, 16, 32, 64)
DEFAULT_PERF_EPS = (64,)
DEFAULT_HBM_GIB_PER_CARD = 96
DEFAULT_PER_RANK_BATCHES = (8, 16, 32, 64, 128, 256)
MIN_MTP_SLOTS = 65  # Physical slots, including the reserved slot zero.
NATIVE_LARGE_BATCHES = (128, 256)
PERF_CONTEXT_TOKENS = 128 * 1024
DEFAULT_TARGET_ACCEPT_RATE = 3.5

DEFAULT_ENGRAM_MODE = "device-full"
ENGRAM_MODES = ("host-full", "device-full")
DEVICE_ENGRAM_PARALLEL_SIZE = WORLD_SIZE
ENGRAM_LAYER_IDS = (1, 14)
ENGRAM_LAYER_ROWS = (384_006_168, 384_016_682)
ENGRAM_TABLE_ROWS = max(ENGRAM_LAYER_ROWS)
ENGRAM_VOCAB_SIZE = 16_000_000  # Lower bound for each prime, independent of table capacity.
ENGRAM_COMPRESSED_VOCAB_SIZE = 99_092
ENGRAM_PAD_TOKEN_ID = 2
MODEL_VOCAB_SIZE = 129_280
ENGRAM_MAX_NGRAM_SIZE = 4
ENGRAM_HISTORY = ENGRAM_MAX_NGRAM_SIZE - 1  # 3
ENGRAM_N_HEADS = 8
ENGRAM_HASH_COLS = ENGRAM_HISTORY * ENGRAM_N_HEADS  # 24
ENGRAM_HEAD_DIM = 256
ENGRAM_SCALE_DIM = ENGRAM_HEAD_DIM // 32  # 8
ENGRAM_ROW_BYTES = ENGRAM_HEAD_DIM + ENGRAM_SCALE_DIM

CACHE_POOL_NAMES = (
    "window_cache_pool",
    "compressed_cache_pool",
    "index_cache_pool",
    "index_cache_scale_pool",
    "state_cache_pool",
    "draft_window_cache",
)

DEVICE_STATE_NAMES = (
    "state_tokens",
    "state_meta",
    "mtp_token_ids_pool",
    "mtp_confidence_pool",
    "mtp_logprobs_index_pool",
    "mtp_logprobs_pool",
)

STATE_VALID = 0
STATE_GENERATION = 1
STATE_ANCHOR = 2
STATE_COMMITTED = 3
STATE_DRAFT_COUNT = 4
STATE_LIMIT = 5
STATE_ENGRAM_HISTORY_START = 6
STATE_ENGRAM_HISTORY_WIDTH = 3

N_TARGET_LAYERS = 40
N_C2A_SOURCES = 3
N_C1A_SOURCES = 1
N_DRAFT_LAYERS = 3
BLOCK_SIZE = 128
C2A_STORAGE_ROWS = 64

_WRITE_CHUNK_BYTES = 64 << 20
_BLOCK_BYTES = 4 * 1024 * 1024  # 4 MiB LZ4 block
_HDR = struct.Struct("<II")

_DTYPE_TO_CODE = {
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
}
_FLOAT8_DTYPES = {
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e8m0fnu": torch.float8_e8m0fnu,
}
_FLOAT8_TO_NAME = {v: k for k, v in _FLOAT8_DTYPES.items()}
_ST_DTYPE_MAP: dict[str, torch.dtype] = {
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def repo_root() -> Path:
    return Path(os.environ.get("V41_EVAL_LIB_ROOT") or Path(__file__).resolve().parents[2]).resolve()


def default_model_dir() -> Path:
    for env_key in ("MODEL_DIR", "PYPTO_DSV4_FLASH_CKPT_DIR", "PYPTO_DSV4_DSPARK_MODEL_DIR"):
        val = os.environ.get(env_key)
        if val:
            return Path(val)
    common = SITE_MODELS / "DeepSeek-V4.1-Flash-1017"
    if common.is_dir():
        return common
    return Path("./DeepSeek-V4.1-Flash")


def default_workdir() -> Path:
    from scripts.v41_dspark_eval.terminal import workdir_default
    return workdir_default()


def question_snapshot_dir(workdir: Path, question: str) -> Path:
    """Keep direct chat snapshots separate from prepared benchmark inputs."""
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
    return workdir / "snapshots" / f"chat_{digest}"


def default_serving_dir(workdir: Path | None = None) -> Path | None:
    val = os.environ.get("PYPTO_SERVING")
    if val:
        return Path(val)
    wd = workdir or default_workdir()
    for cand in (wd / "pypto-serving", repo_root().parent / "pypto-serving"):
        if cand.is_dir():
            return cand
    return None


def bootstrap_python_paths(serving_dir: Path | None = None) -> Path:
    """Ensure pypto-lib, models/deepseek_v4_1_flash, and optional toolchains are importable."""
    root = repo_root()
    candidates: list[Path] = [root / "models/deepseek_v4_1_flash", root]
    sdir = serving_dir or default_serving_dir()
    if sdir is not None and sdir.is_dir():
        candidates.append(sdir.resolve())
    pypto_src = os.environ.get("PYPTO_SRC")
    if pypto_src:
        ps = Path(pypto_src)
        candidates.append(ps / "python")
    if os.environ.get("SIMPLER_ROOT") or pypto_src:
        runtime = Path(os.environ.get("SIMPLER_ROOT") or Path(pypto_src) / "runtime")
        candidates.extend([runtime, runtime / "python"])
    ptoas_root = os.environ.get("PTOAS_ROOT")
    if ptoas_root:
        candidates.append(Path(ptoas_root))
    for path in reversed(candidates):
        s = str(path)
        if path.exists():
            if s in sys.path:
                sys.path.remove(s)
            sys.path.insert(0, s)
    for key in ("PYPTO_LIB", "PYPTO_LIB_DIR", "PYPTO_LIB_ROOT"):
        os.environ[key] = str(root)
    return root


# ---------------------------------------------------------------------------
# Structured Operator Telemetry Logger
# ---------------------------------------------------------------------------

def fmt_bytes(nbytes: float) -> str:
    val = float(nbytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.2f} TiB"


def fmt_gb(nbytes: float) -> str:
    return f"{float(nbytes) / (1024.0 ** 3):.2f} GiB"


def fmt_rate(nbytes: float, elapsed_sec: float) -> str:
    if elapsed_sec <= 1e-6:
        return "n/a"
    return f"{fmt_bytes(nbytes / elapsed_sec)}/s"


def fmt_duration(seconds: float) -> str:
    s = max(0.0, float(seconds))
    if s < 60.0:
        return f"{s:.2f}s"
    m, rem = divmod(s, 60.0)
    if m < 60.0:
        return f"{int(m)}m{rem:04.1f}s"
    h, m = divmod(m, 60.0)
    return f"{int(h)}h{int(m):02d}m{rem:02.0f}s"


_STAGE_NAMES = {
    "STAGE": "阶段", "ENV": "环境", "VERSION": "版本", "CONFIG": "配置", "ASSETS": "数据",
    "SELFTEST": "自检", "PREPARE": "准备", "PREPACK": "权重打包", "COMPILE": "编译",
    "SESSION": "会话", "SERVING": "服务端", "WARMCACHE": "缓存预热", "ENGRAM": "Engram",
    "WEIGHTS": "权重", "KVCACHE": "KV 缓存", "KVBLOCKS": "KV 分块", "HBM": "显存", "PREFILL": "预填充",
    "WARMUP": "预热", "REFTRACE": "参考轨迹", "ACCURACY": "精度", "PERF": "性能",
    "PROMPT": "输入", "OUTPUT": "输出", "RUN": "执行", "TIMING": "计时", "SUMMARY": "汇总",
    "SYNC": "同步", "SETUP": "环境准备", "CHECK": "检查", "BUILD": "构建", "MODEL": "模型",
    "RESULT": "结果", "REPORT": "报告", "LOG": "日志", "WARNING": "警告", "ERROR": "错误",
}


def _cells(text: str) -> int:
    """Count terminal columns for mixed Chinese, Latin and combining characters."""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
               for c in text if not unicodedata.combining(c))


def _fit_line(text: str, width: int) -> str:
    if _cells(text) <= width:
        return text
    used = 0
    for i, char in enumerate(text):
        used += _cells(char)
        if used >= width:
            return text[:i] + "…"
    return text


class _Transfer:
    """Share one completed-byte count among workers without another polling thread."""

    def __init__(self, log: EvalLogger, tag: str, total: int, label: str, start_time: float) -> None:
        self.log, self.tag, self.total = log, tag, total
        self.label, self.start_time = label, start_time
        self.done = 0
        self._lock = threading.Lock()

    def advance(self, nbytes: int, label: str | None = None) -> None:
        with self._lock:
            self.done += nbytes
            self.log.activity(
                self.tag, self.done, self.total, label or self.label,
                elapsed_sec=time.perf_counter() - self.start_time, unit_bytes=True,
            )


class EvalLogger:
    """Scroll detailed milestones by default, or redraw compact progress on a terminal."""

    def __init__(self, start_time: float | None = None) -> None:
        if start_time is None:
            now = time.perf_counter()
            try:
                start_time = float(os.environ.get("V41_EVAL_T0", now))
            except ValueError:
                start_time = now
            if not 0 <= start_time <= now:
                start_time = now
        self._t0 = start_time
        self._lock = threading.Lock()
        self._active: str | None = None
        self._last_refresh: dict[str, float] = {}

    @property
    def verbose(self) -> bool:
        return os.environ.get("V41_EVAL_VERBOSITY") != "compact"

    @property
    def lang(self) -> str:
        return "en" if os.environ.get("V41_EVAL_LANG") == "en" else "zh"

    def text(self, zh: str, en: str) -> str:
        return en if self.lang == "en" else zh

    @property
    def interactive(self) -> bool:
        flag = os.environ.get("V41_EVAL_TTY")
        if flag in ("0", "1"):
            return flag == "1"
        return sys.stdout.isatty() and os.environ.get("TERM") != "dumb"

    def _color(self, text: str, style: str) -> str:
        if self.interactive and "NO_COLOR" not in os.environ:
            return f"\033[{style}m{text}\033[0m"
        return text

    def _prefix(self, tag: str) -> str:
        name = self.text(_STAGE_NAMES.get(tag, tag), tag)
        elapsed = time.perf_counter() - self._t0
        clock = f"{datetime.now():%H:%M:%S}  +{int(elapsed // 60):02d}:{elapsed % 60:04.1f}"
        style = "1;32" if tag in ("RESULT", "SUMMARY", "OUTPUT") else "1;36"
        if tag in ("WARNING", "ERROR"):
            style = "1;33" if tag == "WARNING" else "1;31"
        return self._color(clock, "2") + "  " + self._color(f"[{name}]", style)

    def _emit(self, message: str, *, live: str | None = None, done: bool = False) -> None:
        redraw = self.interactive and live is not None
        line_break = "\n" if self._active and self._active != live else ""
        prefix = "\r\033[2K" if redraw else ""
        self._active = live if redraw and not done else None
        print(line_break + prefix + message, end="" if self._active else "\n", flush=True)

    def info(self, tag: str, message: str) -> None:
        with self._lock:
            self._emit(f"{self._prefix(tag)}  {message}")

    def detail(self, tag: str, message: str) -> None:
        if self.verbose:
            self.info(tag, message)

    def transfer(
        self, tag: str, total_bytes: int, label: str, *, start_time: float | None = None,
    ) -> _Transfer:
        """Count completed transfers across ranks. Call progress separately at milestones."""
        return _Transfer(self, tag, total_bytes, label, time.perf_counter() if start_time is None else start_time)

    def activity(
        self, tag: str, done: float, total: float, label: str, *,
        elapsed_sec: float | None = None, unit_bytes: bool = False, extra: str = "",
    ) -> None:
        """Rate-limit intermediate updates while reserving completion for the verified result."""
        if 0 < done < total:
            self.progress(
                tag, done, total, label, elapsed_sec=elapsed_sec,
                unit_bytes=unit_bytes, extra=extra, intermediate=True,
            )

    def banner(self, title: str, details: dict[str, Any] | None = None) -> None:
        with self._lock:
            width = min(96, shutil.get_terminal_size((96, 24)).columns - 1) if self.interactive else 88
            bar = self._color("─" * max(1, width), "36")
            lines = [bar, f"{self._prefix('STAGE')}  {self._color(title, '1')}"]
            if details:
                align = max(_cells(key) for key in details)
                for key, value in details.items():
                    pad = " " * (align - _cells(key))
                    lines.append(f"  {self._color(key, '2')}{pad}   {value}")
            self._emit("\n".join([*lines, bar]))

    def waiting(self, tag: str, label: str, elapsed_sec: float) -> None:
        """Show elapsed time without fabricating progress for operations such as compilation."""
        with self._lock:
            if self.verbose:
                now = time.perf_counter()
                if elapsed_sec >= 2 and now - self._last_refresh.get(tag, -math.inf) >= 2:
                    self._last_refresh[tag] = now
                    elapsed = self.text("已用时 ", "Elapsed ") + fmt_duration(elapsed_sec)
                    self._emit(f"{self._prefix(tag)}  {elapsed}  ·  {label}")
                return
            if not self.interactive:
                return
            width = max(1, shutil.get_terminal_size((100, 24)).columns - 1)
            name = self.text(_STAGE_NAMES.get(tag, tag), tag)
            frame = "◐◓◑◒"[int(elapsed_sec) % 4]
            line = f"[{name}]  {frame}  {fmt_duration(elapsed_sec)}  {label}"
            self._emit(self._color(_fit_line(line, width), "36"), live=tag)

    def progress(
        self,
        tag: str,
        done: float,
        total: float,
        label: str,
        *,
        elapsed_sec: float | None = None,
        unit_bytes: bool = False,
        extra: str = "",
        intermediate: bool = False,
    ) -> None:
        with self._lock:
            now = time.perf_counter()
            verbose = self.verbose
            # Preserve the first and last samples, while bounding bursts from
            # fast multi-step runs. Failed checks also print a separate error.
            if verbose and tag in ("ACCURACY", "REFTRACE", "PERF") and total > 16 and 1 < done < total:
                if done % math.ceil(total / 12) and now - self._last_refresh.get(tag, -math.inf) < 0.5:
                    return
            if intermediate:
                interval = 1.0 if verbose else 0.2
                if not verbose and not self.interactive:
                    return
                if elapsed_sec is not None and elapsed_sec < interval:
                    return
                if now - self._last_refresh.get(tag, -math.inf) < interval:
                    return
            self._last_refresh[tag] = now
            pct = 100.0 if total <= 0 else min(100.0, max(0.0, 100.0 * done / total))
            if done < total:
                pct = min(99.9, pct)
            qty = f"{fmt_bytes(done)} / {fmt_bytes(total)}" if unit_bytes else f"{int(done)}/{int(total)}"
            metrics = [qty]
            if elapsed_sec is not None and elapsed_sec > 0:
                metrics.append(self.text("用时 ", "elapsed ") + fmt_duration(elapsed_sec))
                if unit_bytes:
                    metrics.append(fmt_rate(done, elapsed_sec))
                if 0 < done < total:
                    eta = elapsed_sec * (total - done) / done
                    metrics.append(self.text("剩余 ", "ETA ") + fmt_duration(eta))
            if extra:
                metrics.append(extra)
            if verbose or not self.interactive:
                percent = self._color(f"{pct:5.1f}%", "1;32" if done >= total else "36")
                self._emit(f"{self._prefix(tag)}  {percent}  {label}  |  " + "  |  ".join(metrics))
                return

            width = max(1, shutil.get_terminal_size((100, 24)).columns - 1)
            name = self.text(_STAGE_NAMES.get(tag, tag), tag)
            size = min(22, width // 6) if width >= 50 else 0
            cells = min(size, int(size * pct / 100))
            meter = "█" * cells + "░" * (size - cells)
            head = f"[{name}]  " + (meter + "  " if size else "") + f"{pct:5.1f}%"
            # Keep the redraw on one line, even when a path or metric is long.
            detail = head + "  " + label + "  ·  " + "  ·  ".join(metrics)
            if done < total:
                # Reserve space for the count and useful measurements before clipping a long label.
                remaining = width - _cells(head) - 4
                suffix = ""
                for metric in metrics:
                    candidate = f"{suffix}  {metric}".strip()
                    if _cells(candidate) <= remaining - 12:
                        suffix = candidate
                brief = _fit_line(label, max(1, remaining - _cells(suffix)))
                detail = _fit_line(f"{head}  {brief}  {suffix}".rstrip(), width)
            self._emit(self._color(detail, "32" if done >= total else "36"), live=tag, done=done >= total)


LOG = EvalLogger()


def _test_logger() -> None:
    """Check both languages, terminal redraws and concurrent plain output on CPU."""
    from contextlib import redirect_stdout
    from io import StringIO
    from unittest.mock import patch

    for lang, expected in (("zh", "权重"), ("en", "WEIGHTS")):
        out = StringIO()
        options = dict(V41_EVAL_LANG=lang, V41_EVAL_TTY="0", V41_EVAL_T0="1", V41_EVAL_VERBOSITY="compact")
        with patch.dict(os.environ, options), redirect_stdout(out):
            log = EvalLogger()
            assert log._t0 == 1.0 and not log.verbose
            log.detail("WEIGHTS", "hidden")
            log.waiting("COMPILE", "hidden", 2)
            log.activity("WEIGHTS", 1, 8, "hidden", elapsed_sec=1)
            log.banner(log.text("设备", "Devices"), {"EP": 8})
            log.progress("WEIGHTS", 1, 2, "DMA", elapsed_sec=2)
            log.progress("WEIGHTS", 2, 2, "DMA", elapsed_sec=4)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda i: log.info("RESULT", f"sample-{i:02d}"), range(16)))
        plain = out.getvalue()
        assert "hidden" not in plain and expected in plain and "50.0%" in plain and "100.0%" in plain
        assert "\r" not in plain and "\033" not in plain and plain.count("DMA") == 2
        assert all(plain.count(f"sample-{i:02d}") == 1 for i in range(16))
    out = StringIO()
    options = dict(V41_EVAL_TTY="1", V41_EVAL_VERBOSITY="compact", COLUMNS="58", NO_COLOR="1")
    with patch.dict(os.environ, options), redirect_stdout(out):
        log.progress("WEIGHTS", 1, 2, "DMA" * 40)
        log.progress("WEIGHTS", 2, 2, "DMA", extra="finished" * 8)
        log.info("RESULT", "ok")
    raw = out.getvalue()
    assert raw.count("\r\033[2K") == 2 and raw.count("\n") == 2
    assert "finished" * 8 in raw and raw.endswith("ok\n")
    assert _cells(raw.split("\r\033[2K")[1]) <= 57 and _cells("A中") == 3

    for tty in ("0", "1"):
        out = StringIO()
        with patch.dict(os.environ, V41_EVAL_TTY=tty, NO_COLOR="1"), redirect_stdout(out):
            os.environ.pop("V41_EVAL_VERBOSITY", None)
            log = EvalLogger(start_time=0)
            assert log.verbose
            log.detail("WEIGHTS", "start")
            with patch.object(time, "perf_counter", return_value=12.0) as clock:
                tx = log.transfer("WEIGHTS", 1000, "DMA", start_time=10.0)
                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(tx.advance, [1] * 800))
                assert tx.done == 800
                log.activity("ENGRAM", 1, 2, "other")
                clock.return_value = 12.99
                tx.advance(50)
                clock.return_value = 13.0
                tx.advance(50)
                tx.advance(100)
                assert tx.done == 1000
                log.progress("WEIGHTS", tx.done, tx.total, "complete", unit_bytes=True)
                log.waiting("COMPILE", "JIT", 13)
                clock.return_value = 14.0
                log.waiting("COMPILE", "JIT", 14)
                clock.return_value = 15.0
                log.waiting("COMPILE", "JIT", 15)
                for step in range(1, 101):
                    log.progress("ACCURACY", step, 100, f"step-{step:03d}")
                log.info("RESULT", "PASS")
        plain = out.getvalue()
        assert "start" in plain and plain.count("DMA") == 2 and "90.0%" in plain
        assert plain.count("100.0%") == 2 and "other" in plain and plain.count("JIT") == 2
        assert "step-001" in plain and "step-100" in plain and plain.count("step-") <= 14
        assert "\r" not in plain and plain.endswith("PASS\n")


# ---------------------------------------------------------------------------
# Topology, Configuration, EPLB Placement & Accept-Rate Planner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExpertTopology:
    """Resolved logical vs physical EP expert counts for target and drafter."""

    ep_mode: int
    eplb: bool
    target_logical_experts: int
    target_local_physical_slots: int
    draft_logical_experts: int
    draft_local_physical_slots: int
    eplb_max_replicas: int = 8

    @property
    def target_total_physical_slots(self) -> int:
        return WORLD_SIZE * self.target_local_physical_slots

    @property
    def draft_total_physical_slots(self) -> int:
        return WORLD_SIZE * self.draft_local_physical_slots

    @property
    def target_redundant_slots_per_rank(self) -> int:
        return self.target_local_physical_slots - (self.target_logical_experts // WORLD_SIZE)

    @property
    def draft_redundant_slots_per_rank(self) -> int:
        return self.draft_local_physical_slots - (self.draft_logical_experts // WORLD_SIZE)

    @property
    def replica_suffix(self) -> str:
        # The original profile and artifact paths used eight columns.
        return "" if self.eplb_max_replicas == 8 else f"_rep{self.eplb_max_replicas}"

    @property
    def weight_profile(self) -> str:
        eplb_tag = "eplb1" if self.eplb else "eplb0"
        return (
            f"ep{self.ep_mode}_{eplb_tag}"
            f"_t{self.target_logical_experts}x{self.target_local_physical_slots}"
            f"_d{self.draft_logical_experts}x{self.draft_local_physical_slots}{self.replica_suffix}"
        )


def resolve_expert_topology(
    ep_mode: int,
    eplb: bool,
    *,
    ep8_target_redundant_per_rank: int = 1,
    ep8_draft_redundant_per_rank: int = 1,
    eplb_max_replicas: int = 8,
) -> ExpertTopology:
    """Match the requested per-rank expert workload on eight physical ranks."""
    if ep_mode not in SUPPORTED_EP_MODES:
        raise ValueError(f"ep_mode must be one of {SUPPORTED_EP_MODES}, got {ep_mode}")
    if eplb_max_replicas < (2 if eplb else 1):
        raise ValueError("eplb_max_replicas must be positive and at least 2 when EPLB is enabled")
    t_local, d_local = 384 // ep_mode, 128 // ep_mode
    t_logical, d_logical = t_local * WORLD_SIZE, d_local * WORLD_SIZE
    if eplb:
        t_local += ep8_target_redundant_per_rank if ep_mode == 8 else 1
        d_local += ep8_draft_redundant_per_rank if ep_mode == 8 else 1
    return ExpertTopology(
        ep_mode=ep_mode,
        eplb=bool(eplb),
        target_logical_experts=t_logical,
        target_local_physical_slots=t_local,
        draft_logical_experts=d_logical,
        draft_local_physical_slots=d_local,
        eplb_max_replicas=eplb_max_replicas,
    )


def engram_layout(mode: str) -> tuple[str, int, int]:
    """Return storage, group size flag, and the unpadded per-layer compile extent."""
    if mode == "host-full":
        return "host", 0, ENGRAM_TABLE_ROWS
    if mode == "device-full":
        return "device", DEVICE_ENGRAM_PARALLEL_SIZE, ENGRAM_TABLE_ROWS
    if mode == "deepinfer":
        raise ValueError(LOG.text(
            "旧版 deepinfer 使用了截断的 Engram 表，请改用 device-full 或 host-full 并重新生成快照。",
            "The obsolete deepinfer mode truncated Engram. Rebuild the snapshot with device-full or host-full.",
        ))
    raise ValueError(f"Expected Engram mode in {ENGRAM_MODES}, got {mode!r}")


@dataclass(frozen=True)
class EvalCaseConfig:
    """Complete compile/run configuration for one V4.1 DSpark decode evaluation case."""

    ep_mode: int
    eplb: bool
    global_batch: int
    routing_mode: str = "real"
    accept_control: bool = False
    lm_head_tp: int = 8
    weight_bank_size: int = 40
    draft_weight_bank_size: int = 3
    engram_mode: str = DEFAULT_ENGRAM_MODE
    packed_routed_weights: bool = True
    enable_chip_swimlane: int = 0
    eplb_max_replicas: int = 8

    def __post_init__(self) -> None:
        resolve_expert_topology(self.ep_mode, self.eplb, eplb_max_replicas=self.eplb_max_replicas)
        if self.global_batch <= 0 or self.global_batch % WORLD_SIZE != 0:
            raise ValueError(f"global_batch ({self.global_batch}) must be a positive multiple of {WORLD_SIZE}")
        if not 1 <= self.per_rank_batch <= 64 and self.per_rank_batch not in NATIVE_LARGE_BATCHES:
            raise ValueError(f"Expected 1..64, 128 or 256 requests per card, got {self.per_rank_batch}")
        if self.routing_mode not in ("real", "balanced"):
            raise ValueError(f"routing_mode must be 'real' or 'balanced', got {self.routing_mode!r}")
        if self.lm_head_tp not in (1, 2, 4, 8):
            raise ValueError(f"lm_head_tp must be in (1, 2, 4, 8), got {self.lm_head_tp}")
        if self.weight_bank_size not in (1, 40):
            raise ValueError(f"weight_bank_size must be 1 or 40, got {self.weight_bank_size}")
        if self.draft_weight_bank_size not in (1, 3):
            raise ValueError(f"draft_weight_bank_size must be 1 or 3, got {self.draft_weight_bank_size}")
        engram_layout(self.engram_mode)

    @property
    def per_rank_batch(self) -> int:
        return self.global_batch // WORLD_SIZE

    @property
    def compiled_per_rank_batch(self) -> int:
        return max(2, self.per_rank_batch)

    @property
    def per_rank_tokens(self) -> int:
        return self.per_rank_batch * DECODE_SEQ

    @property
    def moe_tokens(self) -> int:
        return (self.compiled_per_rank_batch * DECODE_SEQ + 15) // 16 * 16

    @property
    def expert_topology(self) -> ExpertTopology:
        return resolve_expert_topology(
            self.ep_mode, self.eplb, eplb_max_replicas=self.eplb_max_replicas,
        )

    @property
    def engram_storage(self) -> str:
        return engram_layout(self.engram_mode)[0]

    @property
    def engram_parallel_size(self) -> int:
        return engram_layout(self.engram_mode)[1]

    @property
    def engram_table_rows(self) -> int:
        return engram_layout(self.engram_mode)[2]

    @property
    def engram_group_size(self) -> int:
        return self.engram_parallel_size or WORLD_SIZE

    @property
    def engram_shard_rows(self) -> int:
        return (self.engram_table_rows + self.engram_group_size - 1) // self.engram_group_size

    def _case_key(self, batch: int) -> str:
        sw = f"_sw{self.enable_chip_swimlane}" if self.enable_chip_swimlane else ""
        pk = "pk1" if self.packed_routed_weights else "pk0"
        # The original host-full programs already used all ranks and the full checkpoint extent.
        layout = self.engram_mode
        if self.engram_storage == "device":
            layout += f"_p{self.engram_group_size}_rows{self.engram_table_rows}"
        return (
            f"ep{self.ep_mode}_eplb{int(self.eplb)}_gb{batch * WORLD_SIZE}_rb{batch}"
            f"_{self.routing_mode}_acc{int(self.accept_control)}_tp{self.lm_head_tp}"
            f"_wb{self.weight_bank_size}_db{self.draft_weight_bank_size}_{pk}"
            f"_eng-{layout}{sw}{self.expert_topology.replica_suffix}"
        )

    @property
    def case_key(self) -> str:
        return self._case_key(self.per_rank_batch)

    @property
    def artifact_case_key(self) -> str:
        return self._case_key(self.compiled_per_rank_batch)

    def build_model_argv(self, prog: str = "v41_dspark_eval") -> list[str]:
        topo = self.expert_topology
        argv = [
            prog,
            "--ep", str(WORLD_SIZE),
            "--dp", str(WORLD_SIZE),
            "--cp", "1",
            "--lm-head-tp", str(self.lm_head_tp),
            "--decode-batch", str(self.compiled_per_rank_batch),
            "--weight-bank-size", str(self.weight_bank_size),
            "--draft-weight-bank-size", str(self.draft_weight_bank_size),
            "--experts-per-rank", str(topo.target_local_physical_slots),
            "--draft-experts-per-rank", str(topo.draft_local_physical_slots),
            "--engram-storage", self.engram_storage,
            "--engram-parallel-size", str(self.engram_parallel_size),
            "--engram-table-rows", str(self.engram_table_rows),
            "--eplb-max-replicas", str(self.eplb_max_replicas),
        ]
        if self.eplb:
            argv.extend([
                "--eplb",
                "--logical-experts", str(topo.target_logical_experts),
                "--draft-logical-experts", str(topo.draft_logical_experts),
            ])
        else:
            argv.append("--no-eplb")
        argv.append("--accept-control" if self.accept_control else "--no-accept-control")
        if self.routing_mode == "balanced":
            argv.append("--balanced-routing")
        argv.append("--packed-routed-weights" if self.packed_routed_weights else "--no-packed-routed-weights")
        return argv

    def ring_heap_bytes(self) -> tuple[int, int, int, int]:
        padded_batch = 1 << (self.compiled_per_rank_batch - 1).bit_length()
        # Host graph planning reuses intermediate buffers across all layers.
        # Native EP8 stores all experts. Leave room for its larger weight
        # banks while retaining the same independent KV pages per request.
        limit_gib = 4 if self.ep_mode == WORLD_SIZE else 16
        ring0_bytes = min(limit_gib, max(2, padded_batch // 8)) * (1024 ** 3)
        return (ring0_bytes, 2 * (1024 ** 3), 1024 ** 3, 512 * (1024 ** 2))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["per_rank_batch"] = self.per_rank_batch
        data["compiled_per_rank_batch"] = self.compiled_per_rank_batch
        data["moe_tokens"] = self.moe_tokens
        data["case_key"] = self.case_key
        data["artifact_case_key"] = self.artifact_case_key
        data["expert_topology"] = asdict(self.expert_topology)
        data["weight_profile"] = self.expert_topology.weight_profile
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCaseConfig":
        fields = {
            k: data[k]
            for k in (
                "ep_mode", "eplb", "global_batch", "routing_mode", "accept_control",
                "lm_head_tp", "weight_bank_size", "draft_weight_bank_size",
                "engram_mode", "packed_routed_weights", "enable_chip_swimlane",
                "eplb_max_replicas",
            )
            if k in data
        }
        return cls(**fields)


def make_accept_plan(
    num_steps: int,
    world_size: int,
    per_rank_batch: int,
    target_rate: float = DEFAULT_TARGET_ACCEPT_RATE,
) -> torch.Tensor:
    """Distribute the nearest feasible token total across one independent run interval."""
    if num_steps <= 0 or world_size <= 0 or per_rank_batch <= 0:
        raise ValueError("num_steps, world_size, and per_rank_batch must be positive")
    if not 1.0 <= target_rate <= float(DECODE_SEQ):
        raise ValueError(f"target_rate must be in [1.0, {DECODE_SEQ}], got {target_rate}")

    lo = int(math.floor(target_rate))
    global_batch = world_size * per_rank_batch
    total_slots = num_steps * global_batch
    hi_total = round(total_slots * target_rate) - total_slots * lo
    # Hand extra tokens to consecutive requests in rank-interleaved order.
    # Every request gets one extra before any request gets another.
    cumulative = torch.arange(num_steps + 1, dtype=torch.int64) * hi_total // num_steps
    offsets = torch.arange(global_batch).reshape(per_rank_batch, world_size).T
    assigned = (cumulative[:, None, None] + offsets) // global_batch
    return (lo + assigned[1:] - assigned[:-1]).to(torch.int32).contiguous()


def parse_device_ids(device_arg: str, expected_count: int = WORLD_SIZE) -> tuple[int, ...]:
    parts = [p.strip() for p in device_arg.split(",") if p.strip() != ""]
    devices = tuple(int(p) for p in parts)
    if len(devices) != expected_count or len(set(devices)) != expected_count or min(devices) < 0:
        raise ValueError(f"Expected {expected_count} distinct non-negative device IDs, got {device_arg!r}")
    return devices


def save_json(path: Path | str, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checkpoint_identity(model_dir: Path) -> str:
    """Fingerprint checkpoint metadata without streaming the full weight shards."""
    root = model_dir.resolve()
    digest = hashlib.sha256(str(root).encode())
    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        path = root / name
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    for shard in sorted(root.glob("*.safetensors")):
        stat = shard.stat()
        digest.update(f"{shard.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _matches_checkpoint(manifest: dict[str, Any], model_dir: Path, identity: str) -> bool:
    from scripts.v41_dspark_eval.versions import compatible_sources

    return (
        compatible_sources(manifest.get("packer_pins"), "pypto_lib", "pypto_serving")
        and manifest.get("model_dir") == str(model_dir.resolve())
        and manifest.get("checkpoint_identity") == identity
    )


def backing_topology(topo: ExpertTopology) -> ExpertTopology:
    """EP8 uses the accuracy run's rank files and inserts one replica per layer during upload."""
    if topo.ep_mode == 8 and topo.eplb and topo == resolve_expert_topology(
        8, True, eplb_max_replicas=topo.eplb_max_replicas,
    ):
        return resolve_expert_topology(8, False)
    return topo


def _matches_routed_profile(manifest: dict[str, Any], topo: ExpertTopology) -> bool:
    return (
        manifest.get("format") == "v41_dspark_routed_profile_v1"
        and manifest.get("weight_profile") == topo.weight_profile
        and manifest.get("eplb_max_replicas", 8) == topo.eplb_max_replicas
        and all(manifest.get(key) == value for key, value in asdict(topo).items() if key != "eplb_max_replicas")
    )


def validate_prepacked_model(prepacked_dir: Path, model_dir: Path, topo: ExpertTopology) -> None:
    """Check both weight sources before serving or standalone DMA mapping."""
    topo = backing_topology(topo)
    identity = checkpoint_identity(model_dir)
    from scripts.v41_dspark_eval.weight_cache import validate_profile

    for profile in (None, topo):
        validate_profile(prepacked_dir, model_dir, identity, profile)


def build_eplb_placement(
    n_logical: int,
    n_ranks: int,
    local_slots: int,
    *,
    max_replicas: int = 8,
    bank_layers: int = 1,
    hot_experts_per_layer: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build host EPLB placement tables ``(logical_to_physical, replica_count, physical_to_logical)``."""
    n_physical = n_ranks * local_slots
    if n_logical <= 0 or n_ranks <= 0 or local_slots <= 0:
        raise ValueError("n_logical, n_ranks, and local_slots must be positive")
    if n_physical < n_logical:
        raise ValueError(f"physical slots ({n_physical}) < logical experts ({n_logical})")

    l2p = torch.full((bank_layers * n_logical, max_replicas), -1, dtype=torch.int32)
    rc = torch.zeros((bank_layers * n_logical,), dtype=torch.int32)
    p2l = torch.zeros((bank_layers, n_ranks, local_slots), dtype=torch.int32)

    redundant = n_physical - n_logical
    for layer in range(bank_layers):
        if hot_experts_per_layer is not None:
            order = [int(e) for e in hot_experts_per_layer[layer]]
            if len(order) < redundant and redundant > 0:
                order = (order * ((redundant // max(1, len(order))) + 1))[:redundant]
        else:
            order = [i % n_logical for i in range(redundant)]

        counts = [1] * n_logical
        for e in order[:redundant]:
            counts[e] += 1
        if max(counts) > max_replicas:
            raise ValueError(f"layer {layer} max replica count {max(counts)} > max_replicas={max_replicas}")

        base_per_rank = n_logical // n_ranks
        extra_primary = n_logical % n_ranks
        rank_slots: list[list[int]] = [[] for _ in range(n_ranks)]
        cursor = 0
        for r in range(n_ranks):
            take = base_per_rank + (1 if r < extra_primary else 0)
            for _ in range(take):
                rank_slots[r].append(cursor)
                cursor += 1
        assert cursor == n_logical

        for e in order[:redundant]:
            candidates = [r for r in range(n_ranks) if len(rank_slots[r]) < local_slots]
            distinct = [r for r in candidates if e not in rank_slots[r]]
            chosen = min(distinct or candidates, key=lambda r: (len(rank_slots[r]), r))
            rank_slots[chosen].append(e)

        replicas_for_expert: list[list[int]] = [[] for _ in range(n_logical)]
        for r in range(n_ranks):
            assert len(rank_slots[r]) == local_slots
            for local_idx, logical_e in enumerate(rank_slots[r]):
                phys_slot = r * local_slots + local_idx
                p2l[layer, r, local_idx] = logical_e
                replicas_for_expert[logical_e].append(phys_slot)

        base_row = layer * n_logical
        for e in range(n_logical):
            slots = replicas_for_expert[e]
            rc[base_row + e] = len(slots)
            for idx, phys_slot in enumerate(slots):
                l2p[base_row + e, idx] = phys_slot

    return l2p, rc, p2l


def build_eplb_tables(topo: ExpertTopology, num_layers: int, num_draft_layers: int) -> dict[str, torch.Tensor]:
    """Use the same expert placement for checkpoint packing and synthetic runs."""
    if not topo.eplb:
        return {}
    tables = {}
    for prefix, logical, slots, layers in (
        ("", topo.target_logical_experts, topo.target_local_physical_slots, num_layers),
        ("draft_", topo.draft_logical_experts, topo.draft_local_physical_slots, num_draft_layers),
    ):
        l2p, rc, p2l = build_eplb_placement(
            logical, WORLD_SIZE, slots, max_replicas=topo.eplb_max_replicas, bank_layers=layers,
        )
        tables[prefix + "eplb_l2p"] = l2p
        tables[prefix + "eplb_rc"] = rc
        tables[prefix + "eplb_p2l"] = p2l
    return tables


def _load_eplb_tables(profile_dir: Path, topo: ExpertTopology) -> dict[str, torch.Tensor]:
    if not topo.eplb:
        return {}
    backing = backing_topology(topo)
    if backing != topo:
        manifest = load_json(profile_dir / "manifest.json")
        if not _matches_routed_profile(manifest, backing):
            raise ValueError(f"Expected plain EP8 weights in {profile_dir}. Run prepare for EP8.")
        return build_eplb_tables(topo, manifest["num_layers"], manifest["num_draft_layers"])
    path = profile_dir / "eplb_tables.pt"
    if not path.is_file():
        raise FileNotFoundError(f"EPLB tables missing from {profile_dir}. Run prepare to restore them.")
    manifest = load_json(profile_dir / "manifest.json")
    expected = build_eplb_tables(topo, manifest["num_layers"], manifest["num_draft_layers"])
    actual = torch.load(path, map_location="cpu", weights_only=True)
    for name, ref in expected.items():
        value = actual.get(name)
        if not isinstance(value, torch.Tensor) or value.dtype != ref.dtype or not torch.equal(value, ref):
            raise ValueError(f"Invalid {name} in {path}. Run prepare --force for this profile.")
    return actual


def golden_eplb_map_routes(
    logical_ids: torch.Tensor,
    logical_to_physical: torch.Tensor,
    replica_count: torch.Tensor,
    num_tokens: int,
    rank: int,
    layer_id: int,
    *,
    n_logical: int,
    n_ranks: int,
    local_experts: int,
    bank_layers: int,
    balanced: bool = False,
) -> torch.Tensor:
    """Exact CPU reference matching ``decode_moe.eplb_map_routes``."""
    capacity, topk = logical_ids.shape
    out = torch.zeros((capacity, topk), dtype=torch.int32)
    layer_base = (layer_id % bank_layers) * n_logical
    expanded = num_tokens * topk
    rank_offset = rank * expanded + rank
    for row in range(capacity):
        for lane in range(topk):
            logical = int(logical_ids[row, lane])
            phys = 0
            if row < num_tokens and 0 <= logical < n_logical:
                table_row = layer_base + logical
                cnt = max(int(replica_count[table_row]), 1)
                seed = row + lane * 3 + rank * 7 + layer_id * 11
                replica = seed % cnt
                phys = int(logical_to_physical[table_row, replica])
                if balanced:
                    offset = row * topk + lane + rank_offset
                    peer = offset % n_ranks
                    local_slot = (offset // n_ranks) % local_experts
                    if phys >= 0:
                        phys = peer * local_experts + local_slot
            out[row, lane] = phys
    return out


def _test_routing() -> None:
    """Exercise physical EP8 routing, cache compatibility and measured acceptance on CPU."""
    for ep, target, draft in ((8, 48, 16), (16, 24, 8), (32, 12, 4), (64, 6, 2)):
        for enabled in (False, True):
            cfg = EvalCaseConfig(ep, enabled, 8)
            topo = cfg.expert_topology
            assert (topo.target_logical_experts, topo.draft_logical_experts) == (8 * target, 8 * draft)
            assert (topo.target_local_physical_slots, topo.draft_local_physical_slots) == (
                target + enabled, draft + enabled,
            )
            argv = cfg.build_model_argv()
            assert argv[argv.index("--ep") + 1] == "8"
            other = EvalCaseConfig(ep, enabled, 8, eplb_max_replicas=4)
            assert other.artifact_case_key != cfg.artifact_case_key
            assert other.expert_topology.weight_profile != topo.weight_profile
            tables = build_eplb_tables(topo, 1, 1)
            if not enabled:
                assert not tables
                continue
            for prefix, count in (("", target), ("draft_", draft)):
                rc = tables[prefix + "eplb_rc"]
                assert int(rc.min()) == 1 and int(rc.sum()) == 8 * (count + 1)
                primary = tables[prefix + "eplb_l2p"][:, 0]
                assert torch.equal(tables[prefix + "eplb_p2l"].flatten()[primary], torch.arange(8 * count))

    for batch in DEFAULT_PER_RANK_BATCHES:
        gb = batch * WORLD_SIZE
        plan = make_accept_plan(10, WORLD_SIZE, batch)
        assert bool((plan.sum(dim=0) == 35).all())
        assert bool((plan[:-1] + plan[1:] == 7).all())
        assert bool((plan.sum(dim=(1, 2)) == 7 * gb // 2).all())
        per_rank = plan.sum(dim=2)
        assert bool((per_rank.amax(dim=1) - per_rank.amin(dim=1) <= 1).all())

    topo = resolve_expert_topology(64, True)
    with tempfile.TemporaryDirectory() as tmp:
        profile = Path(tmp)
        save_json(profile / "manifest.json", {"num_layers": 1, "num_draft_layers": 1})
        try:
            _load_eplb_tables(profile, topo)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("Missing EPLB tables accepted")
        tables = build_eplb_tables(topo, 1, 1)
        torch.save(tables, profile / "eplb_tables.pt")
        _load_eplb_tables(profile, topo)
        tables["draft_eplb_l2p"].zero_()
        torch.save(tables, profile / "eplb_tables.pt")
        try:
            _load_eplb_tables(profile, topo)
        except ValueError:
            pass
        else:
            raise AssertionError("Zero EPLB lookup accepted")


# ---------------------------------------------------------------------------
# Full Checkpoint Engram Hash Tables & Streaming HBM Loader
# ---------------------------------------------------------------------------

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    limit = math.isqrt(n)
    d = 5
    while d <= limit:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


@lru_cache(maxsize=1)
def _engram_primes() -> tuple[int, ...]:
    """Use consecutive unused primes across heads, n-grams and both layers."""
    values = []
    candidate = ENGRAM_VOCAB_SIZE
    while len(values) < len(ENGRAM_LAYER_IDS) * ENGRAM_HASH_COLS:
        if _is_prime(candidate):
            values.append(candidate)
        candidate += 1
    return tuple(values)


def _engram_columns() -> tuple[torch.Tensor, torch.Tensor]:
    primes = torch.tensor(_engram_primes(), dtype=torch.int32).reshape(len(ENGRAM_LAYER_IDS), ENGRAM_HASH_COLS)
    ends = primes.cumsum(1, dtype=torch.int32)
    if int(primes[0, 0]) != 16_000_057 or tuple(ends[:, -1].tolist()) != ENGRAM_LAYER_ROWS:
        raise ValueError("Engram prime buckets do not cover the checkpoint layers exactly")
    return primes, ends - primes


def build_compressed_token_map(tokenizer_path: Path | str) -> tuple[list[int], int]:
    from tokenizers import Regex, Tokenizer, normalizers

    backend = Tokenizer.from_file(str(tokenizer_path))
    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    vocab_size = backend.get_vocab_size(with_added_tokens=True)
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for token_id in range(vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...],
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> torch.Tensor:
    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        rng = np.random.default_rng(10007 * layer_id)
        values = rng.integers(0, bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(torch.tensor(values * 2 + 1, dtype=torch.int64))
    return torch.stack(rows, dim=0)


@dataclass(frozen=True)
class EngramHashTables:
    """Shared prefill/decode hash inputs. table_rows includes only the final shard padding."""

    mode: str
    table_rows: int
    parallel_size: int
    shard_rows: int
    pad_token_id: int
    compressed_pad_id: int
    token_map: torch.Tensor
    multipliers: torch.Tensor
    primes: torch.Tensor
    offsets: torch.Tensor

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {
            "engram_token_map": self.token_map,
            "engram_multipliers": self.multipliers,
            "engram_primes": self.primes,
            "engram_offsets": self.offsets,
        }


def _validate_engram_config(config: dict[str, Any]) -> None:
    """Check the V4.1 Flash ABI before reading the tokenizer or allocating any windows."""
    required = {
        "vocab_size": MODEL_VOCAB_SIZE,
        "engram_layer_ids": list(ENGRAM_LAYER_IDS),
        "engram_num_embeddings": list(ENGRAM_LAYER_ROWS),
        "engram_max_ngram_size": ENGRAM_MAX_NGRAM_SIZE,
        "engram_n_heads": ENGRAM_N_HEADS,
        "engram_head_dim": ENGRAM_HEAD_DIM,
        "engram_vocab_size": ENGRAM_VOCAB_SIZE,
        "engram_compressed_vocab_size": ENGRAM_COMPRESSED_VOCAB_SIZE,
    }
    for name, expected in required.items():
        if config.get(name) != expected:
            raise ValueError(f"Invalid checkpoint {name}: expected {expected}, got {config.get(name)}")
    for name in ("engram_pad_id", "engram_pad_token_id"):
        if config.get(name, ENGRAM_PAD_TOKEN_ID) != ENGRAM_PAD_TOKEN_ID:
            raise ValueError(f"Invalid checkpoint {name}: expected {ENGRAM_PAD_TOKEN_ID}")


def _validate_engram_tensor(name: str, value: Any, dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    if (
        not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.layout != torch.strided
        or value.dtype != dtype or tuple(value.shape) != shape
    ):
        raise ValueError(f"Expected a CPU {dtype} tensor of shape {shape} for {name}")


def validate_engram_tables(tables: EngramHashTables, *, mode: str | None = None) -> None:
    """Validate the full hash ABI and the physical shape separately."""
    _, parallel, rows = engram_layout(tables.mode)
    group = parallel or WORLD_SIZE
    shard_rows = (rows + group - 1) // group
    if mode is not None and tables.mode != mode:
        raise ValueError(f"Expected Engram mode {mode}, got {tables.mode}")
    if (tables.parallel_size, tables.shard_rows, tables.table_rows) != (parallel, shard_rows, shard_rows * group):
        raise ValueError("Engram windows must cover the full checkpoint with only shard-tail padding")
    _validate_engram_tensor("engram_token_map", tables.token_map, torch.int32, (MODEL_VOCAB_SIZE,))
    pad = int(tables.token_map[ENGRAM_PAD_TOKEN_ID])
    if tables.pad_token_id != ENGRAM_PAD_TOKEN_ID or tables.compressed_pad_id != pad:
        raise ValueError("Engram padding token disagrees with the token map")
    token_map = tables.token_map.numpy()
    if token_map.min() < 0 or token_map.max() >= ENGRAM_COMPRESSED_VOCAB_SIZE:
        raise ValueError("Engram token map contains an invalid compressed token ID")
    if not np.bincount(token_map, minlength=ENGRAM_COMPRESSED_VOCAB_SIZE).all():
        raise ValueError("Engram token map is missing compressed vocabulary entries")
    expected_mult = compute_hash_multipliers(ENGRAM_LAYER_IDS, ENGRAM_MAX_NGRAM_SIZE, ENGRAM_COMPRESSED_VOCAB_SIZE)
    primes, offsets = _engram_columns()
    for name, reference in (("multipliers", expected_mult), ("primes", primes), ("offsets", offsets)):
        actual = getattr(tables, name)
        _validate_engram_tensor(name, actual, reference.dtype, tuple(reference.shape))
        if not torch.equal(actual, reference):
            raise ValueError(f"Engram {name} disagree with the full checkpoint")


def engram_hash_identity(tables: EngramHashTables) -> str:
    """Hash only the four canonical model inputs, independent of physical placement."""
    validate_engram_tables(tables)
    digest = hashlib.sha256(b"deepseek_v4_1_flash/engram-hash/v1\0")
    for name, tensor in tables.as_dict().items():
        digest.update(name.encode() + b"\0")
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_engram_inputs(tables: EngramHashTables, host_meta: dict[str, Any]) -> None:
    """Reject a missing or changed snapshot tensor before copying it to the live ABI."""
    validate_engram_tables(tables)
    for name, expected in tables.as_dict().items():
        actual = host_meta.get(name)
        _validate_engram_tensor(name, actual, expected.dtype, tuple(expected.shape))
        if not torch.equal(actual, expected):
            raise ValueError(f"Snapshot {name} differs from the full checkpoint hash inputs")


def build_engram_hash_tables(
    model_dir: Path | str,
    *,
    mode: str = DEFAULT_ENGRAM_MODE,
    table_rows: int | None = None,
    parallel_size: int | None = None,
    world_size: int = WORLD_SIZE,
) -> EngramHashTables:
    """Build the identical full checkpoint hash partition for host and device lookup."""
    _, parallel, rows = engram_layout(mode)
    if world_size != WORLD_SIZE or table_rows not in (None, rows) or parallel_size not in (None, parallel):
        raise ValueError(f"{mode} requires {WORLD_SIZE} ranks, {rows} rows and parallel_size={parallel}")
    model_path = Path(model_dir)
    raw_cfg = load_json(model_path / "config.json")
    _validate_engram_config(raw_cfg.get("text_config", raw_cfg))
    lookup, compressed_vocab = build_compressed_token_map(model_path / "tokenizer.json")
    if compressed_vocab != ENGRAM_COMPRESSED_VOCAB_SIZE:
        raise ValueError(f"Expected {ENGRAM_COMPRESSED_VOCAB_SIZE} compressed tokens, got {compressed_vocab}")
    if not ENGRAM_PAD_TOKEN_ID < len(lookup) <= MODEL_VOCAB_SIZE:
        raise ValueError(f"Invalid Engram tokenizer vocabulary size: {len(lookup)}")
    compressed_pad = lookup[ENGRAM_PAD_TOKEN_ID]
    token_map = torch.full((MODEL_VOCAB_SIZE,), compressed_pad, dtype=torch.int32)
    token_map[:len(lookup)] = torch.tensor(lookup, dtype=torch.int32)
    primes, offsets = _engram_columns()
    group = parallel or world_size
    shard_rows = (rows + group - 1) // group
    tables = EngramHashTables(
        mode=mode,
        table_rows=shard_rows * group,
        parallel_size=parallel,
        shard_rows=shard_rows,
        pad_token_id=ENGRAM_PAD_TOKEN_ID,
        compressed_pad_id=compressed_pad,
        token_map=token_map,
        multipliers=compute_hash_multipliers(ENGRAM_LAYER_IDS, ENGRAM_MAX_NGRAM_SIZE, compressed_vocab),
        primes=primes,
        offsets=offsets,
    )
    validate_engram_tables(tables, mode=mode)
    return tables


def compute_engram_hashes_cpu(
    token_ids: torch.Tensor,
    tables: EngramHashTables,
    history_newest_first: list[int] | None = None,
) -> torch.Tensor:
    validate_engram_tables(tables)
    raw = [int(t) for t in token_ids.tolist()]
    hist = list(history_newest_first or [])
    pad_compressed = int(tables.token_map[tables.pad_token_id].item())
    n_tokens = len(raw)
    out = torch.empty((len(ENGRAM_LAYER_IDS), n_tokens, ENGRAM_HASH_COLS), dtype=torch.int32)
    for layer in range(len(ENGRAM_LAYER_IDS)):
        mult = tables.multipliers[layer]
        primes = tables.primes[layer]
        offsets = tables.offsets[layer]
        for pos in range(n_tokens):
            rolling = 0
            blocked = False
            for shift in range(ENGRAM_HISTORY + 1):
                if pos >= shift:
                    tok = raw[pos - shift]
                else:
                    h_idx = shift - pos - 1
                    tok = hist[h_idx] if h_idx < len(hist) else -1
                if tok < 0:
                    blocked = True
                comp = pad_compressed if blocked else int(tables.token_map[tok].item())
                prod = int(np.int64(comp) * np.int64(int(mult[shift].item())))
                rolling = int(np.int64(rolling) ^ np.int64(prod))
                if shift > 0:
                    for head in range(ENGRAM_N_HEADS):
                        col = (shift - 1) * ENGRAM_N_HEADS + head
                        p = int(primes[col].item())
                        out[layer, pos, col] = (rolling % p) + int(offsets[col].item())
    return out


def _engram_checkpoint_spans(model_dir: Path) -> dict[str, list[tuple[Path, int, int]]]:
    """Validate both embedding banks before allocating a large device domain."""
    index = load_json(model_dir / "model.safetensors.index.json")["weight_map"]
    headers: dict[Path, tuple[int, dict, int]] = {}
    spans = {}
    for buffer, field, width, dtype in (
        ("engram_payload", "weight", ENGRAM_HEAD_DIM, "F8_E4M3"),
        ("engram_scales", "scale", ENGRAM_SCALE_DIM, "F8_E8M0"),
    ):
        spans[buffer] = []
        for layer, rows in zip(ENGRAM_LAYER_IDS, ENGRAM_LAYER_ROWS, strict=True):
            name = f"layers.{layer}.engram.embed.{field}"
            if name not in index:
                raise ValueError(f"Missing Engram checkpoint tensor {name}")
            path = model_dir / index[name]
            if path not in headers:
                base, header, _ = read_safetensors_header(path)
                headers[path] = base, header, path.stat().st_size
            base, header, size = headers[path]
            meta = header.get(name, {})
            if meta.get("dtype") != dtype or meta.get("shape") != [rows, width]:
                raise ValueError(f"Expected {name} to be {dtype} [{rows}, {width}] in {path}")
            start, end = meta.get("data_offsets", ())
            if type(start) is not int or type(end) is not int:
                raise ValueError(f"Expected integer offsets for {name} in {path}")
            if start < 0 or end - start != rows * width or base + end > size:
                raise ValueError(f"Invalid or truncated Engram tensor {name} in {path}")
            spans[buffer].append((path, base + start, rows))
    return spans


def engram_checkpoint_files(model_dir: Path) -> list[Path]:
    """The packed projection weights do not contain the two FP8 embedding banks."""
    spans = _engram_checkpoint_spans(model_dir)
    return list(dict.fromkeys(path for columns in spans.values() for path, _, _ in columns))


def _resolve_domain_buffer(domain: Any, rank: int, buffer_name: str) -> Any:
    native = domain._native
    ctx = native.local_context(rank) if hasattr(native, "local_context") else native.contexts[rank]
    return ctx.buffers[buffer_name]


class ResidentDeviceEngram:
    """Lay out both complete embedding banks by contiguous rank-local rows."""

    def __init__(
        self,
        worker: Any,
        model_dir: Path | str,
        tables: EngramHashTables,
        *,
        world_size: int = WORLD_SIZE,
        zero_fill: bool = False,
        chunk_rows: int = 262_144,
        packed: bool = False,
    ) -> None:
        validate_engram_tables(tables, mode="device-full")
        if world_size != WORLD_SIZE or chunk_rows <= 0:
            raise ValueError(f"Device Engram requires {WORLD_SIZE} ranks and a positive chunk size")
        spans = None if zero_fill else _engram_checkpoint_spans(Path(model_dir))
        from pypto import DataType
        from pypto.runtime import DomainBufferSpec

        self.worker = worker
        self.tables = tables
        self.world_size = world_size
        self.group_size = tables.parallel_size or world_size
        self.shard_rows = tables.shard_rows
        self._domain = None

        total_rows = len(ENGRAM_LAYER_IDS) * self.shard_rows
        bytes_per_card = total_rows * (ENGRAM_HEAD_DIM + ENGRAM_SCALE_DIM)
        total_8card_bytes = bytes_per_card * world_size
        LOG.info(
            "ENGRAM",
            LOG.text(
                f"分配完整设备端 Engram，两层分别为 {ENGRAM_LAYER_ROWS[0]:,} 和 {ENGRAM_LAYER_ROWS[1]:,} 行，"
                f"{self.group_size} 卡一组，"
                f"每个分片 {self.shard_rows:,} 行。每卡 {fmt_gb(bytes_per_card)}，总计 {fmt_gb(total_8card_bytes)}，"
                f"数据来源为{'零填充' if zero_fill else '真实权重'}。",
                f"Allocating full device Engram with {ENGRAM_LAYER_ROWS[0]:,} and {ENGRAM_LAYER_ROWS[1]:,} rows "
                f"(group={self.group_size}, {self.shard_rows:,} rows/shard, "
                f"{fmt_gb(bytes_per_card)}/card, {fmt_gb(total_8card_bytes)} total, "
                f"source={'zero-fill' if zero_fill else 'real checkpoint'})",
            ),
        )
        if packed:
            specs = (DomainBufferSpec("engram_payload", (total_rows, ENGRAM_ROW_BYTES), DataType.UINT8),)
        else:
            specs = (
                DomainBufferSpec("engram_scales", (total_rows, ENGRAM_SCALE_DIM), DataType.UINT8),
                DomainBufferSpec("engram_payload", (total_rows, ENGRAM_HEAD_DIM), DataType.UINT8),
            )
        self._domain = worker.create_comm_domain(
            members=tuple(range(world_size)),
            buffers=specs,
            memory_source="device",
            workspace_engines=(),
            window_sources=None,
        )
        t0 = time.perf_counter()
        try:
            self.scales = None if packed else self._domain.tensor("engram_scales")
            self.payload = self._domain.tensor("engram_payload")
            self._populate(spans, chunk_rows=chunk_rows, total_8card_bytes=total_8card_bytes, packed=packed)
        except BaseException:
            self.close()
            raise
        elapsed = time.perf_counter() - t0
        self.telemetry = {
            "mode": tables.mode,
            "storage": "device",
            "table_rows": tables.table_rows,
            "checkpoint_layer_rows": list(ENGRAM_LAYER_ROWS),
            "engram_hash_identity": engram_hash_identity(tables),
            "parallel_size": self.group_size,
            "shard_rows": self.shard_rows,
            "zero_fill": zero_fill,
            "bytes_per_card": bytes_per_card,
            "total_bytes_8cards": total_8card_bytes,
            "elapsed_sec": round(elapsed, 3),
            "agg_gib_per_s": round((total_8card_bytes / (1024.0 ** 3)) / max(elapsed, 1e-6), 2),
        }
        LOG.info(
            "ENGRAM",
            LOG.text(
                f"设备端 Engram 就绪，每卡 {fmt_gb(bytes_per_card)}，{world_size} 卡合计 {fmt_gb(total_8card_bytes)}，"
                f"用时 {fmt_duration(elapsed)}，总带宽 {fmt_rate(total_8card_bytes, elapsed)}。",
                f"Device Engram ready: {fmt_gb(bytes_per_card)}/card ({fmt_gb(total_8card_bytes)} across "
                f"{world_size} cards) in {fmt_duration(elapsed)} ({fmt_rate(total_8card_bytes, elapsed)} agg)",
            ),
        )

    def _populate(
        self,
        spans: dict[str, list[tuple[Path, int, int]]] | None,
        *,
        chunk_rows: int,
        total_8card_bytes: int,
        packed: bool = False,
    ) -> None:
        worker = self.worker._w
        started = time.perf_counter()
        source = LOG.text("合成零值", "Synthetic zeros") if spans is None else LOG.text("完整权重", "Checkpoint")
        upload = LOG.transfer("ENGRAM", total_8card_bytes, source, start_time=started)
        fields = (
            ("engram_payload", ENGRAM_HEAD_DIM, 0),
            ("engram_scales", ENGRAM_SCALE_DIM, 127),
        )
        # Both ABIs read the same checkpoint. The packed ABI interleaves the
        # payload and scales in the staging buffer before one copy per chunk.
        groups = (fields,) if packed else tuple((field,) for field in fields)
        for columns in groups:
            name = columns[0][0]
            width = sum(size for _, size, _ in columns)
            # One buffer per shard is reused only after each synchronous transfer completes.
            targets = [_resolve_domain_buffer(self._domain, rank, name) for rank in range(self.world_size)]
            with ExitStack() as buffers:
                staging = []
                for _ in range(self.group_size):
                    buf = worker.create_buffer(chunk_rows * width)
                    buffers.callback(worker.release_buffer, buf)
                    staging.append(buf)

                def upload_shard(shard: int) -> None:
                    buf = staging[shard]
                    data = np.ndarray((chunk_rows, width), dtype=np.uint8, buffer=buf.shm.buf)
                    # Split windows support reading directly into shared memory.
                    # Packed windows reuse one contiguous scratch array per shard.
                    scratch = np.empty(chunk_rows * ENGRAM_HEAD_DIM, np.uint8) if packed else data.reshape(-1)
                    peers = range(shard, self.world_size, self.group_size)
                    first_row = shard * self.shard_rows
                    for slot, layer in enumerate(ENGRAM_LAYER_IDS):
                        label = f"{source}  ·  {name}  ·  L{layer}"
                        with ExitStack() as files:
                            sources = []
                            start = 0
                            for field, stride, synthetic_byte in columns:
                                dest = data[:, start:start + stride]
                                if spans is None:
                                    dest.fill(synthetic_byte)
                                else:
                                    path, base, rows = spans[field][slot]
                                    stream = files.enter_context(path.open("rb", buffering=0))
                                    stream.seek(base + first_row * stride)
                                    sources.append((stream, path, rows, dest))
                                start += stride
                            for offset in range(0, self.shard_rows, chunk_rows):
                                count = min(chunk_rows, self.shard_rows - offset)
                                size = count * width
                                for stream, path, rows, dest in sources:
                                    stride = dest.shape[1]
                                    valid = max(0, min(count, rows - first_row - offset)) * stride
                                    received = 0
                                    while received < valid:
                                        n = stream.readinto(scratch[received:valid])
                                        if not n:
                                            raise EOFError(f"Truncated Engram layer {layer} in {path}")
                                        received += n
                                    # Both layers have the same physical stride, but distinct real row counts.
                                    scratch[valid:count * stride].fill(0)
                                    if packed:
                                        dest[:count] = scratch[:count * stride].reshape(count, stride)
                                dst = (slot * self.shard_rows + offset) * width
                                for rank in peers:
                                    worker.copy_to(targets[rank], buf, dst_offset=dst, nbytes=size)
                                upload.advance(size * len(peers), label)

                with ThreadPoolExecutor(max_workers=self.group_size) as pool:
                    list(pool.map(upload_shard, range(self.group_size)))
                LOG.progress(
                    "ENGRAM", upload.done, total_8card_bytes,
                    LOG.text(f"已上传 {name}，层 {ENGRAM_LAYER_IDS}", f"Uploaded {name} (layers {ENGRAM_LAYER_IDS})"),
                    elapsed_sec=time.perf_counter() - started, unit_bytes=True,
                )

    def close(self) -> None:
        if self._domain is not None:
            domain = self._domain
            self._domain = None
            self.scales = None
            self.payload = None
            domain.release()


def _test_engram_upload() -> None:
    """Exercise the device upload loop with small in-memory shards and unequal layer tails."""
    from io import BytesIO
    from types import SimpleNamespace
    from unittest.mock import patch

    class ShortReader(BytesIO):
        def readinto(self, view):
            return super().readinto(view[:max(1, len(view) // 2)])

    def copy_to(target, source, *, dst_offset, nbytes):
        assert dst_offset + nbytes <= len(target)
        target[dst_offset:dst_offset + nbytes] = source.shm.buf[:nbytes]

    rows = 5
    widths = {"engram_payload": ENGRAM_HEAD_DIM, "engram_scales": ENGRAM_SCALE_DIM}
    spans, files, expected = {}, {}, {}
    for name, width in widths.items():
        spans[name], expected[name] = [], []
        for slot, count in enumerate((32, 38)):
            path = Path(f"{name}.{slot}")
            seed = 1 if name == "engram_payload" else 128
            raw = b"".join(bytes([seed + slot * 50 + row]) * width for row in range(count))
            files[path] = b"prefix" + raw + b"trailing bytes"
            spans[name].append((path, 6, count))
            expected[name].append(raw.ljust(WORLD_SIZE * rows * width, b"\0"))

    # Both banks can share their files with scales. Warm each physical file once.
    with patch.dict(globals(), {"_engram_checkpoint_spans": lambda _: dict(spans, extra=spans["engram_payload"])}):
        assert engram_checkpoint_files(Path(".")) == list(files)
    with patch.object(os, "geteuid", return_value=-1), patch.object(os, "access", return_value=False):
        assert file_page_cache_pct(Path(__file__)) is None

    for packed, synthetic in ((False, False), (False, True), (True, False), (True, True)):
        output = {"engram_payload": ENGRAM_ROW_BYTES} if packed else widths
        targets = [{k: bytearray([255]) * (2 * rows * width) for k, width in output.items()}
                   for _ in range(WORLD_SIZE)]
        released = []
        worker = SimpleNamespace(
            create_buffer=lambda size: SimpleNamespace(shm=SimpleNamespace(buf=memoryview(bytearray(size)))),
            release_buffer=released.append, copy_to=copy_to,
        )
        resident = object.__new__(ResidentDeviceEngram)
        resident.worker = SimpleNamespace(_w=worker)
        resident.world_size = resident.group_size = WORLD_SIZE
        resident.shard_rows = rows
        contexts = [SimpleNamespace(buffers=target) for target in targets]
        resident._domain = SimpleNamespace(_native=SimpleNamespace(contexts=contexts))
        total = 2 * WORLD_SIZE * rows * sum(widths.values())
        with patch.object(Path, "open", lambda path, *a, **kw: ShortReader(files[path])), patch.object(LOG, "progress"):
            resident._populate(None if synthetic else spans, chunk_rows=3, total_8card_bytes=total, packed=packed)
        assert len(released) == len(output) * WORLD_SIZE
        for rank, target in enumerate(targets):
            columns = {}
            for name, width in widths.items():
                size = rows * width
                reference = b"".join(bank[rank * size:(rank + 1) * size] for bank in expected[name])
                if synthetic:
                    reference = bytes([127 if name == "engram_scales" else 0]) * (2 * size)
                columns[name] = reference
            if packed:
                combined = b"".join(columns[key][i * width:(i + 1) * width]
                                    for i in range(rows * 2) for key, width in widths.items())
                columns = {"engram_payload": combined}
            assert target == columns, (rank, packed, synthetic)


@contextmanager
def open_engram_domain(
    worker: Any,
    model_dir: Path | str,
    tables: EngramHashTables,
    *,
    world_size: int = WORLD_SIZE,
    zero_fill: bool = False,
    packed: bool = False,
):
    """Yield scales, payload and telemetry. Packed rows have no separate scales tensor."""
    if world_size != WORLD_SIZE:
        raise ValueError(f"Engram requires {WORLD_SIZE} physical ranks")
    if packed and tables.mode != "device-full":
        raise ValueError("Packed Engram rows require device-full windows")
    if tables.mode == "device-full":
        engram = ResidentDeviceEngram(worker, model_dir, tables, world_size=world_size, zero_fill=zero_fill,
                                      packed=packed)
        try:
            yield engram.scales, engram.payload, engram.telemetry
        finally:
            engram.close()
        return

    if tables.mode == "host-full":
        validate_engram_tables(tables, mode="host-full")
        if zero_fill:
            raise ValueError("--zero-engram is a synthetic device-full performance option only")
        from pypto_serving.model.deepseek_v41.engram import EngramLayout, EngramWindowSources
        from pypto_serving.model.deepseek_v41.weight_loader import V41WeightLoader

        t0 = time.perf_counter()
        model_path = Path(model_dir)
        raw_cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        text_cfg = raw_cfg.get("text_config", raw_cfg)
        _validate_engram_config(text_cfg)
        layout = EngramLayout.from_config(text_cfg)
        store = V41WeightLoader(model_path, tp_size=1, tp_rank=0, ep_size=world_size, ep_rank=0).store
        ws = EngramWindowSources(store, layout, world_size, compiled_rows=tables.table_rows)
        domain = None
        try:
            with ws.open() as sources:
                domain = worker.create_comm_domain(
                    members=tuple(range(world_size)),
                    buffers=ws.domain_buffer_specs(),
                    memory_source="host",
                    workspace_engines=(),
                    window_sources=sources,
                )
            telemetry = {
                "mode": "host-full",
                "storage": "host",
                "table_rows": tables.table_rows,
                "checkpoint_layer_rows": list(ENGRAM_LAYER_ROWS),
                "engram_hash_identity": engram_hash_identity(tables),
                "parallel_size": 0,
                "shard_rows": tables.shard_rows,
                "zero_fill": False,
                "host_bytes_per_card": len(ENGRAM_LAYER_IDS) * tables.shard_rows * (ENGRAM_HEAD_DIM + ENGRAM_SCALE_DIM),
                "bytes_per_card": 0,
                "total_bytes_8cards": 0,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }
            size = fmt_bytes(telemetry["host_bytes_per_card"])
            elapsed = fmt_duration(telemetry["elapsed_sec"])
            LOG.info("ENGRAM", LOG.text(
                f"主机端完整 Engram 已加载，每卡 {size}，用时 {elapsed}。",
                f"Host-full Engram ({size}/card) ready in {elapsed}",
            ))
            yield domain.tensor("engram_scales"), domain.tensor("engram_payload"), telemetry
        finally:
            if domain is not None:
                domain.release()
        return

    raise ValueError(f"Unsupported engram mode: {tables.mode!r}")


# ---------------------------------------------------------------------------
# Safetensors Streaming, Offline Weight Prepack & Live-Progress HBM Uploader
# ---------------------------------------------------------------------------

def write_safetensors_streaming(
    output_path: Path,
    tensors: dict[str, torch.Tensor],
    *,
    metadata: dict[str, str] | None = None,
) -> tuple[dict[str, str], int]:
    """Write contiguous CPU tensors atomically to safetensors, returning ``(float8_fields, total_bytes)``."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    float8_fields: dict[str, str] = {}
    ordered_names = sorted(tensors, key=lambda n: -tensors[n].element_size())
    header: dict[str, Any] = {}
    offset = 0
    prepared: list[tuple[str, torch.Tensor]] = []
    for name in ordered_names:
        t = tensors[name]
        if t.device.type != "cpu" or not t.is_contiguous():
            t = t.detach().cpu().contiguous()
        if t.dtype in _FLOAT8_TO_NAME:
            float8_fields[name] = _FLOAT8_TO_NAME[t.dtype]
            view_t = t.view(torch.uint8)
            code = "U8"
        else:
            view_t = t
            code = _DTYPE_TO_CODE[t.dtype]
        nbytes = int(view_t.numel() * view_t.element_size())
        header[name] = {"dtype": code, "shape": list(view_t.shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        prepared.append((name, view_t))

    meta = dict(metadata or {})
    meta["float8_fields"] = json.dumps(float8_fields, sort_keys=True)
    header["__metadata__"] = meta
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)

    tmp_path = None
    writing = LOG.transfer("PREPACK", offset, LOG.text("写入 ", "Writing ") + output_path.name)
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{output_path.name}.", suffix=".tmp",
            dir=output_path.parent, delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(struct.pack("<Q", len(encoded)))
            f.write(encoded)
            for _name, view_t in prepared:
                raw = memoryview(view_t.view(torch.uint8).reshape(-1).numpy())
                for start in range(0, len(raw), _WRITE_CHUNK_BYTES):
                    writing.advance(f.write(raw[start : start + _WRITE_CHUNK_BYTES]))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return float8_fields, offset


def open_safetensors_dict(path: Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    result: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
        float8_fields = json.loads(meta.get("float8_fields", "{}"))
        for key in reader.keys():
            t = reader.get_tensor(key)
            if key in float8_fields:
                t = t.view(_FLOAT8_DTYPES[float8_fields[key]])
            result[key] = t
    return result


def read_safetensors_header(path: Path) -> tuple[int, dict[str, dict[str, Any]], dict[str, str]]:
    with path.open("rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        if not 0 < header_len <= min(100_000_000, os.fstat(f.fileno()).st_size - 8):
            raise ValueError(f"Invalid safetensors header length in {path}")
        header = json.loads(f.read(header_len).decode("utf-8"))
    meta = header.pop("__metadata__", {}) or {}
    f8 = json.loads(meta.get("float8_fields", "{}"))
    return 8 + header_len, header, f8


def safetensors_entry_dtype(name: str, entry: dict[str, Any], f8: dict[str, str]) -> torch.dtype:
    if name in f8:
        return _FLOAT8_DTYPES[f8[name]]
    dt = str(entry["dtype"])
    if dt not in _ST_DTYPE_MAP:
        raise ValueError(f"Unsupported safetensors dtype {dt!r} for {name}")
    return _ST_DTYPE_MAP[dt]


def stream_file_span_to_buffers(
    file_obj: Any,
    file_offset: int,
    total_bytes: int,
    dst_bufs: list[Any],
    simpler_w: Any,
    host_buf: Any,
    chunk_bytes: int,
    copy_pool: ThreadPoolExecutor | None = None,
    transfer: _Transfer | None = None,
) -> None:
    mv = host_buf.shm.buf
    file_obj.seek(file_offset)
    off = 0
    while off < total_bytes:
        n = min(chunk_bytes, total_bytes - off)
        view = mv[:n]
        got = 0
        while got < n:
            r_cnt = file_obj.readinto(view[got:])
            if not r_cnt:
                raise EOFError(f"Unexpected EOF streaming safetensors at offset {file_offset + off + got}")
            got += r_cnt
        if len(dst_bufs) == 1 or copy_pool is None:
            for db in dst_bufs:
                simpler_w.copy_to(db, host_buf, dst_offset=off, nbytes=n)
        else:
            list(copy_pool.map(
                lambda db, _o=off, _n=n: simpler_w.copy_to(db, host_buf, dst_offset=_o, nbytes=_n),
                dst_bufs,
            ))
        off += n
        if transfer is not None:
            transfer.advance(n * len(dst_bufs))


def _pack_target_engram_weights(loader: Any, text_cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    from pypto_serving.model.deepseek_v41.weight_spec import pack_mx_scale
    from models.deepseek_v4_1_flash.engram import pack_engram_projection

    layer_ids = tuple(int(v) for v in text_cfg["engram_layer_ids"])
    wkv_list, scale_list, gate_list = [], [], []
    for layer in layer_ids:
        wkv = loader.store.load_tensor(f"layers.{layer}.engram.wkv.weight")
        scale = loader.store.load_tensor(f"layers.{layer}.engram.wkv.scale")
        q = loader.store.load_tensor(f"layers.{layer}.engram.q_weight").float()
        k = loader.store.load_tensor(f"layers.{layer}.engram.k_weight").float()
        wkv_list.append(wkv.t().contiguous())
        scale_list.append(
            pack_mx_scale(scale.view(torch.uint8).t().repeat_interleave(32, dim=1)).view(torch.float8_e8m0fnu)
        )
        gate_list.append((q * k).to(torch.float32))
    packed_wkv, packed_scale = pack_engram_projection(torch.stack(wkv_list, dim=0), torch.cat(scale_list, dim=0))
    return {
        "engram_wkv": packed_wkv.contiguous(),
        "engram_wkv_scale": packed_scale.contiguous(),
        "engram_weight": torch.stack(gate_list, dim=0).contiguous(),
    }


def prepack_shared_backbone(
    model_dir: Path,
    out_dir: Path,
    *,
    num_layers: int = 40,
    num_draft_layers: int = 3,
    force: bool = False,
) -> Path:
    """Prepack all rank-invariant (non-routed) target + drafter + head + engram weights ONCE."""
    shared_dir = Path(out_dir) / "shared_backbone"
    manifest_path = shared_dir / "manifest.json"
    identity = checkpoint_identity(model_dir)
    if manifest_path.is_file() and not force:
        existing = load_json(manifest_path)
        if (
            existing.get("num_layers") == num_layers
            and existing.get("num_draft_layers") == num_draft_layers
            and _matches_checkpoint(existing, model_dir, identity)
            and all((shared_dir / f"{name}.safetensors").is_file() for name in (
                "heads_and_engram", "backbone_layers", "draft_shared",
            ))
        ):
            LOG.info("PREPACK", LOG.text(
                f"复用已打包的共享权重  {shared_dir}",
                f"Cache hit: reusing shared_backbone at {shared_dir}",
            ))
            return shared_dir

    bootstrap_python_paths()
    from pypto_serving.model.common.weights.nz import pack_nz
    from pypto_serving.model.deepseek_v41.dspark_weights import (
        DSPARK_LAYER_SOURCE_TO_ABI,
        V41DSparkWeightContract,
    )
    from pypto_serving.model.deepseek_v41.weight_loader import (
        V41WeightLoader,
        pack_megamoe_shared_panels,
        plan_layers,
    )
    from pypto_serving.model.deepseek_v41.weight_spec import (
        fp8_input_major,
        pack_grouped_wo_a,
        pack_qkv_proj_weights,
        pack_wo_b,
    )

    t0 = time.perf_counter()
    shared_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = raw_cfg["text_config"]
    layers = plan_layers(raw_cfg)
    kv_sources = tuple(int(v) for v in text_cfg["kv_source_layer_ids"])
    index_sources = tuple(int(v) for v in text_cfg["index_source_layer_ids"])
    c2a_sources = tuple(layer.layer_id for layer in layers if layer.mode == "c2a_full")

    loader = V41WeightLoader(
        model_dir, tp_size=1, tp_rank=0, ep_size=WORLD_SIZE, ep_rank=0,
        max_load_bytes=16 << 30, native_moe=True,
    )

    LOG.info("PREPACK", LOG.text(
        "[1/3] 正在打包输出头、嵌入层、最终归一化及 Engram 投影权重…",
        "[1/3] Packing heads, embeddings, final norm, and Engram projections...",
    ))
    heads_tensors: dict[str, torch.Tensor] = {
        "target_embedding_weight": loader.store.load_tensor("embed.weight").to(torch.bfloat16).contiguous(),
        "final_norm_weight": loader.load("norm.weight").weight.to(torch.bfloat16).contiguous(),
        "lm_head_weight_t": loader.store.load_tensor("head.weight").to(torch.bfloat16).t().contiguous(),
    }
    heads_tensors.update(_pack_target_engram_weights(loader, text_cfg))
    dspark_contract = V41DSparkWeightContract(loader)
    for abi_name, tensor in dspark_contract.load_heads().tensors.items():
        prefix = "draft_" if abi_name in ("main_proj_weight", "main_proj_scale", "main_norm_weight") else "markov_"
        heads_tensors[f"{prefix}{abi_name}"] = tensor.contiguous()
    _, heads_bytes = write_safetensors_streaming(shared_dir / "heads_and_engram.safetensors", heads_tensors)
    del heads_tensors
    LOG.info("PREPACK", LOG.text(
        f"[1/3] 已写入 heads_and_engram.safetensors  {fmt_gb(heads_bytes)}  ·  {fmt_duration(time.perf_counter() - t0)}",
        f"[1/3] Wrote heads_and_engram.safetensors ({fmt_gb(heads_bytes)}) in {fmt_duration(time.perf_counter() - t0)}",
    ))

    LOG.info("PREPACK", LOG.text(
        f"[2/3] 正在打包目标模型的 {num_layers} 层共享权重…",
        f"[2/3] Packing {num_layers} target backbone shared layers...",
    ))
    t_bb = time.perf_counter()
    per_layer_lists: dict[str, list[torch.Tensor]] = {
        k: [] for k in (
            "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_weight",
            "kv_norm_weight", "attn_sink", "wo_a", "wo_a_scale", "wo_b", "wo_b_scale",
            "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm_weight",
            "shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale",
            "shared_w3", "shared_w3_scale",
            "wq_a", "wq_a_scale", "q_norm_weight", "wq_b", "wq_b_scale", "wkv", "wkv_scale",
        )
    }
    wqkv_list, wqkv_indexed_list, c2a_wkv_list, c2a_wgate_list, comp_norm_list = [], [], [], [], []
    c1a_wkv_tensor: torch.Tensor | None = None
    index_wk_slots: list[torch.Tensor | None] = [None] * len(index_sources)
    index_norm_slots: list[torch.Tensor | None] = [None] * len(index_sources)
    index_wproj_slots: list[torch.Tensor | None] = [None] * len(index_sources)
    index_wqb_slots: list[torch.Tensor | None] = [None] * len(index_sources)
    index_wqb_scale_slots: list[torch.Tensor | None] = [None] * len(index_sources)

    completed_layers = 0
    layer_lock = threading.Lock()

    def _pack_one_target_layer(layer_id: int) -> dict[str, torch.Tensor]:
        nonlocal completed_layers
        l_loader = V41WeightLoader(
            model_dir, tp_size=1, tp_rank=0, ep_size=WORLD_SIZE, ep_rank=0,
            max_load_bytes=8 << 30, native_moe=True,
        )
        prefix = f"layers.{layer_id}."
        out: dict[str, torch.Tensor] = {}
        for dst, src in (
            ("hc_attn_fn", "hc_attn_fn"), ("hc_attn_scale", "hc_attn_scale"),
            ("hc_attn_base", "hc_attn_base"), ("attn_norm_weight", "attn_norm.weight"),
            ("q_norm_weight", "attn.q_norm.weight"), ("kv_norm_weight", "attn.kv_norm.weight"),
            ("attn_sink", "attn.attn_sink"),
            ("hc_ffn_fn", "hc_ffn_fn"), ("hc_ffn_scale", "hc_ffn_scale"),
            ("hc_ffn_base", "hc_ffn_base"), ("ffn_norm_weight", "ffn_norm.weight"),
        ):
            out[dst] = l_loader.load(prefix + src).weight.contiguous()
        for name in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
            b = l_loader.load(f"{prefix}attn.{name}.weight")
            out[name] = b.weight.contiguous()
            if b.scale is not None:
                out[name + "_scale"] = b.scale.contiguous()
        for name in ("w1", "w2", "w3"):
            b = l_loader.load(f"{prefix}ffn.shared_experts.{name}.weight")
            out["shared_" + name] = b.weight.contiguous()
            out["shared_" + name + "_scale"] = b.scale.contiguous()
        if layer_id in kv_sources:
            out["compressor_wkv"] = l_loader.load(prefix + "attn.compressor.wkv.weight").weight.contiguous()
            out["compressor_norm_weight"] = l_loader.load(prefix + "attn.compressor.norm.weight").weight.contiguous()
            out["index_wk"] = l_loader.load(prefix + "attn.indexer.wk.weight").weight.contiguous()
            out["index_norm_weight"] = l_loader.load(prefix + "attn.indexer.k_norm.weight").weight.contiguous()
            if layers[layer_id].mode == "c2a_full":
                out["compressor_wgate"] = l_loader.load(prefix + "attn.compressor.wgate.weight").weight.contiguous()
        if layer_id in index_sources:
            b = l_loader.load(prefix + "attn.indexer.wq_b.weight")
            out["index_wq_b"] = b.weight.contiguous()
            out["index_wq_b_scale"] = b.scale.contiguous()
            out["index_weights_proj"] = l_loader.load(prefix + "attn.indexer.weights_proj.weight").weight.contiguous()
            out["wqkv_indexed"] = pack_qkv_proj_weights(
                out["wq_a"], out["wq_a_scale"], out["wq_b"], out["wq_b_scale"],
                out["wkv"], out["wkv_scale"], out["q_norm_weight"],
                out["index_wq_b"], out["index_wq_b_scale"],
            ).contiguous()
        else:
            out["wqkv"] = pack_qkv_proj_weights(
                out["wq_a"], out["wq_a_scale"], out["wq_b"], out["wq_b_scale"],
                out["wkv"], out["wkv_scale"], out["q_norm_weight"],
            ).contiguous()
        with layer_lock:
            completed_layers += 1
            milestone = completed_layers % 10 == 0 or completed_layers == num_layers
            report = LOG.progress if milestone else LOG.activity
            report(
                "PREPACK", completed_layers, num_layers, LOG.text("目标模型共享层", "Target backbone layers"),
                elapsed_sec=time.perf_counter() - t_bb,
            )
        return out

    with ThreadPoolExecutor(max_workers=8) as pool:
        layer_results = list(pool.map(_pack_one_target_layer, range(num_layers)))

    for layer_id, d in enumerate(layer_results):
        for k in per_layer_lists:
            per_layer_lists[k].append(d[k])
        if layer_id in index_sources:
            idx_slot = index_sources.index(layer_id)
            wqkv_indexed_list.append(d["wqkv_indexed"])
            index_wproj_slots[idx_slot] = d["index_weights_proj"]
            index_wqb_slots[idx_slot] = d["index_wq_b"]
            index_wqb_scale_slots[idx_slot] = d["index_wq_b_scale"]
        else:
            wqkv_list.append(d["wqkv"])
        if layer_id in kv_sources:
            comp_norm_list.append(d["compressor_norm_weight"])
            idx_slot = index_sources.index(layer_id)
            index_wk_slots[idx_slot] = d["index_wk"]
            index_norm_slots[idx_slot] = d["index_norm_weight"]
            if layers[layer_id].mode == "c2a_full":
                c2a_wkv_list.append(d["compressor_wkv"])
                c2a_wgate_list.append(d["compressor_wgate"])
            elif layers[layer_id].mode == "c1a_full":
                c1a_wkv_tensor = d["compressor_wkv"]
    del layer_results

    LOG.detail("PREPACK", LOG.text(
        f"正在合并 {num_layers} 层的共享权重与 {len(index_sources)} 组索引投影。",
        f"Combining shared weights for {num_layers} layers and {len(index_sources)} index projections.",
    ))
    backbone_tensors: dict[str, torch.Tensor] = {k: torch.stack(v, dim=0).contiguous() for k, v in per_layer_lists.items()}
    if wqkv_list:
        backbone_tensors["wqkv"] = torch.stack(wqkv_list, dim=0).contiguous()
    if wqkv_indexed_list:
        backbone_tensors["wqkv_indexed"] = torch.stack(wqkv_indexed_list, dim=0).contiguous()
    if c2a_wkv_list:
        backbone_tensors["c2a_compressor_wkv"] = torch.stack(c2a_wkv_list, dim=0).contiguous()
        backbone_tensors["c2a_compressor_wgate"] = torch.stack(c2a_wgate_list, dim=0).contiguous()
    if c1a_wkv_tensor is not None:
        backbone_tensors["c1a_compressor_wkv"] = c1a_wkv_tensor.contiguous()
    if comp_norm_list:
        backbone_tensors["compressor_norm_weight"] = torch.stack(comp_norm_list, dim=0).contiguous()
    if any(x is not None for x in index_wk_slots):
        sample_wk = next(x for x in index_wk_slots if x is not None)
        sample_in = next(x for x in index_norm_slots if x is not None)
        backbone_tensors["index_wk"] = torch.stack([x if x is not None else torch.zeros_like(sample_wk) for x in index_wk_slots], dim=0).contiguous()
        backbone_tensors["index_norm_weight"] = torch.stack([x if x is not None else torch.zeros_like(sample_in) for x in index_norm_slots], dim=0).contiguous()
    if any(x is not None for x in index_wproj_slots):
        sample_wp = next(x for x in index_wproj_slots if x is not None)
        sample_qb = next(x for x in index_wqb_slots if x is not None)
        sample_qbs = next(x for x in index_wqb_scale_slots if x is not None)
        backbone_tensors["index_weights_proj"] = torch.stack([x if x is not None else torch.zeros_like(sample_wp) for x in index_wproj_slots], dim=0).contiguous()
        backbone_tensors["index_wq_b"] = torch.stack([x if x is not None else torch.zeros_like(sample_qb) for x in index_wqb_slots], dim=0).contiguous()
        backbone_tensors["index_wq_b_scale"] = torch.stack([x if x is not None else torch.zeros_like(sample_qbs) for x in index_wqb_scale_slots], dim=0).contiguous()

    _, bb_bytes = write_safetensors_streaming(shared_dir / "backbone_layers.safetensors", backbone_tensors)
    del backbone_tensors, per_layer_lists
    LOG.info("PREPACK", LOG.text(
        f"[2/3] 已写入 backbone_layers.safetensors  {fmt_gb(bb_bytes)}  ·  {fmt_duration(time.perf_counter() - t_bb)}",
        f"[2/3] Wrote backbone_layers.safetensors ({fmt_gb(bb_bytes)}) in {fmt_duration(time.perf_counter() - t_bb)}",
    ))

    LOG.info("PREPACK", LOG.text(
        f"[3/3] 正在打包草稿模型的 {num_draft_layers} 层共享权重…",
        f"[3/3] Packing {num_draft_layers} drafter shared layers...",
    ))
    t_dr = time.perf_counter()
    draft_shared_lists: dict[str, list[torch.Tensor]] = {}
    for dl in range(num_draft_layers):
        layer_raw = dspark_contract._load_layer_for_rank(dl)
        prefix = f"mtp.{dl}."
        out: dict[str, torch.Tensor] = {}
        for suffix, abi_name in DSPARK_LAYER_SOURCE_TO_ABI.items():
            if suffix.endswith(".scale") or abi_name in ("gate_weight", "correction_bias"):
                continue
            val = layer_raw[prefix + suffix]
            if suffix in (
                "attn.wq_a.weight", "attn.wq_b.weight", "attn.wkv.weight",
                "ffn.shared_experts.w1.weight", "ffn.shared_experts.w2.weight", "ffn.shared_experts.w3.weight",
            ):
                scale_val = layer_raw[prefix + suffix.removesuffix(".weight") + ".scale"]
                w, s = fp8_input_major(val, scale_val)
                w = pack_nz(w)
                if suffix.startswith("ffn.shared_experts."):
                    w = pack_megamoe_shared_panels(w, is_w2=suffix.endswith(".w2.weight"))
                out[abi_name] = w.contiguous()
                out[abi_name + "_scale"] = s.contiguous()
            elif suffix == "attn.wo_a.weight":
                w, s = pack_grouped_wo_a(val, layer_raw[prefix + "attn.wo_a.scale"], int(text_cfg["o_groups"]))
                out[abi_name] = w.contiguous()
                out[abi_name + "_scale"] = s.contiguous()
            elif suffix == "attn.wo_b.weight":
                w, s = pack_wo_b(val, layer_raw[prefix + "attn.wo_b.scale"])
                out[abi_name] = w.contiguous()
                out[abi_name + "_scale"] = s.contiguous()
            else:
                out[abi_name] = val.contiguous()
        out["wqkv"] = pack_qkv_proj_weights(
            out["wq_a"], out["wq_a_scale"], out["wq_b"], out["wq_b_scale"],
            out["wkv"], out["wkv_scale"], out["q_norm_weight"],
        ).contiguous()
        for ob in ("wq_a", "wq_a_scale", "q_norm_weight", "wq_b", "wq_b_scale"):
            out.pop(ob)
        for k, v in out.items():
            draft_shared_lists.setdefault(f"draft_{k}", []).append(v)
        del layer_raw

    draft_shared_tensors = {k: torch.stack(v, dim=0).contiguous() for k, v in draft_shared_lists.items()}
    _, dr_bytes = write_safetensors_streaming(shared_dir / "draft_shared.safetensors", draft_shared_tensors)
    del draft_shared_tensors, draft_shared_lists
    LOG.info("PREPACK", LOG.text(
        f"[3/3] 已写入 draft_shared.safetensors  {fmt_gb(dr_bytes)}  ·  {fmt_duration(time.perf_counter() - t_dr)}",
        f"[3/3] Wrote draft_shared.safetensors ({fmt_gb(dr_bytes)}) in {fmt_duration(time.perf_counter() - t_dr)}",
    ))

    from scripts.v41_dspark_eval.versions import pinned_sources

    save_json(manifest_path, {
        "format": "v41_dspark_shared_backbone_v1",
        "packer_pins": pinned_sources("pypto_lib", "pypto_serving"),
        "model_dir": str(model_dir.resolve()),
        "checkpoint_identity": identity,
        "num_layers": num_layers,
        "num_draft_layers": num_draft_layers,
        "kv_sources": list(kv_sources),
        "index_sources": list(index_sources),
        "c2a_sources": list(c2a_sources),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    })
    LOG.info("PREPACK", LOG.text(
        f"共享权重打包完成，合计 {fmt_gb(heads_bytes + bb_bytes + dr_bytes)}，"
        f"用时 {fmt_duration(time.perf_counter() - t0)}。",
        f"Finished shared_backbone ({fmt_gb(heads_bytes + bb_bytes + dr_bytes)}) in {fmt_duration(time.perf_counter() - t0)}",
    ))
    return shared_dir


def prepack_routed_profile(
    model_dir: Path,
    out_dir: Path,
    topo: ExpertTopology,
    *,
    num_layers: int = 40,
    num_draft_layers: int = 3,
    force: bool = False,
    reuse_ranks: frozenset[int] = frozenset(),
) -> Path:
    """Prepack rank-sharded gate + MegaMoE routed FP4 weights & scales for one (ep_mode, eplb) profile."""
    topo = backing_topology(topo)
    profile_dir = Path(out_dir) / "routed" / topo.weight_profile
    manifest_path = profile_dir / "manifest.json"
    identity = checkpoint_identity(model_dir)
    if manifest_path.is_file() and not force:
        existing = load_json(manifest_path)
        if (
            existing.get("num_layers") == num_layers
            and existing.get("num_draft_layers") == num_draft_layers
            and _matches_checkpoint(existing, model_dir, identity)
            and _matches_routed_profile(existing, topo)
            and all((profile_dir / f"rank{rank}.safetensors").is_file() for rank in range(WORLD_SIZE))
        ):
            if topo.eplb and not (profile_dir / "eplb_tables.pt").is_file():
                tables = build_eplb_tables(topo, num_layers, num_draft_layers)
                torch.save(tables, profile_dir / "eplb_tables.pt")
                LOG.info("PREPACK", LOG.text(
                    f"已为 {topo.weight_profile} 补齐 EPLB 映射表。",
                    f"Restored missing EPLB tables for {topo.weight_profile}",
                ))
            _load_eplb_tables(profile_dir, topo)
            LOG.info("PREPACK", LOG.text(
                f"复用已打包的路由权重  {profile_dir}",
                f"Cache hit: reusing routed profile {topo.weight_profile} at {profile_dir}",
            ))
            return profile_dir

    bootstrap_python_paths()
    from pypto_serving.model.deepseek_v41.weight_loader import (
        V41WeightLoader,
        pack_native_expert,
        stack_expert_scales,
    )

    t0 = time.perf_counter()
    profile_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)
    LOG.info(
        "PREPACK",
        LOG.text(
            f"打包路由权重 {topo.weight_profile}  ·  EP{topo.ep_mode}  ·  EPLB {'开启' if topo.eplb else '关闭'}  |  "
            f"目标模型 {topo.target_logical_experts} 个逻辑专家，每卡 {topo.target_local_physical_slots} 个槽位  |  "
            f"草稿模型 {topo.draft_logical_experts} 个逻辑专家，每卡 {topo.draft_local_physical_slots} 个槽位",
            f"Packing routed profile {topo.weight_profile} (EP{topo.ep_mode}, EPLB={'ON' if topo.eplb else 'OFF'}, "
            f"target={topo.target_logical_experts} logical -> {topo.target_local_physical_slots}/rank, "
            f"draft={topo.draft_logical_experts} logical -> {topo.draft_local_physical_slots}/rank)",
        ),
    )
    store = V41WeightLoader(
        model_dir, tp_size=1, tp_rank=0, ep_size=WORLD_SIZE, ep_rank=0,
        max_load_bytes=16 << 30, native_moe=True,
    ).store

    if topo.eplb:
        tables = build_eplb_tables(topo, num_layers, num_draft_layers)
        t_p2l, d_p2l = tables["eplb_p2l"], tables["draft_eplb_p2l"]
        torch.save(tables, profile_dir / "eplb_tables.pt")
        LOG.info(
            "PREPACK",
            LOG.text(
                f"EPLB 映射表已生成，目标模型每层冗余 {topo.target_total_physical_slots - topo.target_logical_experts} 个槽位，"
                f"草稿模型每层冗余 {topo.draft_total_physical_slots - topo.draft_logical_experts} 个槽位。",
                f"Generated EPLB placement tables: target redundant={topo.target_total_physical_slots - topo.target_logical_experts}/layer, "
                f"draft redundant={topo.draft_total_physical_slots - topo.draft_logical_experts}/layer",
            ),
        )
    else:
        t_p2l = torch.arange(topo.target_logical_experts, dtype=torch.int32).reshape(1, WORLD_SIZE, topo.target_local_physical_slots).expand(num_layers, -1, -1).clone()
        d_p2l = torch.arange(topo.draft_logical_experts, dtype=torch.int32).reshape(1, WORLD_SIZE, topo.draft_local_physical_slots).expand(num_draft_layers, -1, -1).clone()

    target_gate_weight = torch.stack([
        store.load_tensor(f"layers.{lid}.ffn.gate.weight")[: topo.target_logical_experts].to(torch.bfloat16).contiguous()
        for lid in range(num_layers)
    ], dim=0).contiguous()
    target_corr_bias = torch.stack([
        store.load_tensor(f"layers.{lid}.ffn.gate.bias")[: topo.target_logical_experts].to(torch.float32).contiguous()
        for lid in range(num_layers)
    ], dim=0).contiguous()
    draft_gate_weight = torch.stack([
        store.load_tensor(f"mtp.{dl}.ffn.gate.weight")[: topo.draft_logical_experts].to(torch.bfloat16).contiguous()
        for dl in range(num_draft_layers)
    ], dim=0).contiguous()
    draft_corr_bias = torch.stack([
        store.load_tensor(f"mtp.{dl}.ffn.gate.bias")[: topo.draft_logical_experts].to(torch.float32).contiguous()
        for dl in range(num_draft_layers)
    ], dim=0).contiguous()

    def _pack_expert(prefix: str, expert_id: int) -> dict[str, torch.Tensor]:
        out = {}
        for proj in ("w1", "w2", "w3"):
            w = store.load_tensor(f"{prefix}ffn.experts.{expert_id}.{proj}.weight")
            s = store.load_tensor(f"{prefix}ffn.experts.{expert_id}.{proj}.scale")
            pw, ps = pack_native_expert(w, s, is_w2=(proj == "w2"))
            out[f"routed_{proj}"] = pw
            out[f"routed_{proj}_scale"] = ps
        return out

    total_written = 0
    for rank in range(WORLD_SIZE):
        # Only the transactional cache passes ranks checked against the same contract.
        if rank in reuse_ranks:
            continue
        rt0 = time.perf_counter()
        packing = LOG.text(
            f"R{rank} 路由专家打包，每层目标模型 {topo.target_local_physical_slots} 个槽位，"
            f"草稿模型 {topo.draft_local_physical_slots} 个槽位",
            f"Packing R{rank} experts with {topo.target_local_physical_slots} target and "
            f"{topo.draft_local_physical_slots} draft slots per layer",
        )
        LOG.detail("PREPACK", packing)
        rank_tensors: dict[str, torch.Tensor] = {
            "gate_weight": target_gate_weight,
            "correction_bias": target_corr_bias,
            "draft_gate_weight": draft_gate_weight,
            "draft_correction_bias": draft_corr_bias,
        }
        t_w = {k: [] for k in ("routed_w1", "routed_w2", "routed_w3")}
        t_s = {k: [] for k in ("routed_w1_scale", "routed_w2_scale", "routed_w3_scale")}
        with ThreadPoolExecutor(max_workers=min(8, max(2, topo.target_local_physical_slots))) as pool:
            for layer_id in range(num_layers):
                logical_ids = [int(x) for x in t_p2l[layer_id, rank].tolist()]
                packed = list(pool.map(lambda eid, lid=layer_id: _pack_expert(f"layers.{lid}.", eid), logical_ids))
                for proj in ("w1", "w2", "w3"):
                    t_w[f"routed_{proj}"].append(torch.stack([p[f"routed_{proj}"] for p in packed], dim=0))
                    t_s[f"routed_{proj}_scale"].append(stack_expert_scales([p[f"routed_{proj}_scale"] for p in packed], native_moe=True))
                del packed
                LOG.activity(
                    "PREPACK", layer_id + 1, num_layers + num_draft_layers,
                    LOG.text(f"R{rank} 目标模型路由专家", f"R{rank} target experts"),
                    elapsed_sec=time.perf_counter() - rt0,
                )
        for k, vals in {**t_w, **t_s}.items():
            rank_tensors[k] = torch.stack(vals, dim=0).contiguous()
        del t_w, t_s

        d_w = {k: [] for k in ("draft_routed_w1", "draft_routed_w2", "draft_routed_w3")}
        d_s = {k: [] for k in ("draft_routed_w1_scale", "draft_routed_w2_scale", "draft_routed_w3_scale")}
        with ThreadPoolExecutor(max_workers=min(8, max(2, topo.draft_local_physical_slots))) as pool:
            for dl in range(num_draft_layers):
                logical_ids = [int(x) for x in d_p2l[dl, rank].tolist()]
                packed = list(pool.map(lambda eid, lid=dl: _pack_expert(f"mtp.{lid}.", eid), logical_ids))
                for proj in ("w1", "w2", "w3"):
                    d_w[f"draft_routed_{proj}"].append(torch.stack([p[f"routed_{proj}"] for p in packed], dim=0))
                    d_s[f"draft_routed_{proj}_scale"].append(stack_expert_scales([p[f"routed_{proj}_scale"] for p in packed], native_moe=True))
                del packed
                LOG.activity(
                    "PREPACK", num_layers + dl + 1, num_layers + num_draft_layers,
                    LOG.text(f"R{rank} 草稿模型路由专家", f"R{rank} draft experts"),
                    elapsed_sec=time.perf_counter() - rt0,
                )
        for k, vals in {**d_w, **d_s}.items():
            rank_tensors[k] = torch.stack(vals, dim=0).contiguous()
        del d_w, d_s

        _, r_bytes = write_safetensors_streaming(profile_dir / f"rank{rank}.safetensors", rank_tensors)
        total_written += r_bytes
        del rank_tensors
        LOG.progress(
            "PREPACK", rank + 1, WORLD_SIZE,
            LOG.text(
                f"已写入 {topo.weight_profile}/rank{rank}.safetensors  {fmt_gb(r_bytes)}",
                f"Wrote {topo.weight_profile}/rank{rank}.safetensors ({fmt_gb(r_bytes)})",
            ),
            elapsed_sec=time.perf_counter() - t0, extra=LOG.text("本卡 ", "Rank ") + fmt_duration(time.perf_counter() - rt0),
        )

    from scripts.v41_dspark_eval.versions import pinned_sources

    save_json(manifest_path, {
        "format": "v41_dspark_routed_profile_v1",
        "packer_pins": pinned_sources("pypto_lib", "pypto_serving"),
        "model_dir": str(model_dir.resolve()),
        "checkpoint_identity": identity,
        "weight_profile": topo.weight_profile,
        "ep_mode": topo.ep_mode,
        "eplb": topo.eplb,
        "target_logical_experts": topo.target_logical_experts,
        "target_local_physical_slots": topo.target_local_physical_slots,
        "draft_logical_experts": topo.draft_logical_experts,
        "draft_local_physical_slots": topo.draft_local_physical_slots,
        "eplb_max_replicas": topo.eplb_max_replicas,
        "num_layers": num_layers,
        "num_draft_layers": num_draft_layers,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    })
    LOG.info("PREPACK", LOG.text(
        f"路由权重 {topo.weight_profile} 已打包，合计 {fmt_gb(total_written)}，"
        f"用时 {fmt_duration(time.perf_counter() - t0)}。",
        f"Finished routed profile {topo.weight_profile} ({fmt_gb(total_written)} total) in {fmt_duration(time.perf_counter() - t0)}",
    ))
    return profile_dir


def file_page_cache_pct(path: Path | str) -> float | None:
    """Estimate Linux page-cache residency percentage [0..100] via sampled mincore(2) (<5ms/file)."""
    try:
        p = Path(path)
        info = p.stat()
        # Linux may return an all-resident mincore vector when the caller
        # neither owns the mapping's file nor has write access to it.
        if info.st_uid != os.geteuid() and not os.access(p, os.W_OK):
            return None
        sz = info.st_size
        if sz <= 0:
            return 100.0
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        page_size = os.sysconf("SC_PAGE_SIZE")
        fd = os.open(str(p), os.O_RDONLY)
        try:
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            try:
                arr = np.frombuffer(mm, dtype=np.uint8)
                base_addr = int(arr.ctypes.data)
                # Full check for files <= 64 MiB; 16 evenly spaced 4 MiB windows for multi-GiB files.
                win_bytes = 4 << 20
                if sz <= (64 << 20):
                    offsets = [0]
                    lengths = [sz]
                else:
                    n_wins = 16
                    stride = max(win_bytes, ((sz - win_bytes) // (n_wins - 1)) & ~(page_size - 1))
                    offsets = [min(i * stride, (sz - win_bytes) & ~(page_size - 1)) for i in range(n_wins)]
                    lengths = [win_bytes] * n_wins
                res_pages, tot_pages = 0, 0
                for off, ln in zip(offsets, lengths, strict=True):
                    n_p = (ln + page_size - 1) // page_size
                    vec = np.empty(n_p, dtype=np.uint8)
                    rc = libc.mincore(
                        ctypes.c_void_p(base_addr + off),
                        ctypes.c_size_t(ln),
                        ctypes.c_void_p(int(vec.ctypes.data)),
                    )
                    if rc != 0:
                        del arr
                        return None
                    res_pages += int((vec & 1).sum())
                    tot_pages += n_p
                del arr
                return round(100.0 * res_pages / max(1, tot_pages), 1)
            finally:
                mm.close()
        finally:
            os.close(fd)
    except Exception:
        return None


def warm_page_cache(paths: list[Path], *, label: str = "prepacked files") -> dict[str, Any]:
    """Sequentially read files on CPU into the OS page cache (avoids multi-stream disk seek thrashing)."""
    existing = [Path(p).resolve() for p in paths if Path(p).is_file()]
    total_bytes = sum(p.stat().st_size for p in existing)
    if not existing or total_bytes == 0:
        return {"files": 0, "bytes": 0, "elapsed_sec": 0.0}

    LOG.info(
        "WARMCACHE",
        LOG.text(
            f"正在顺序预热 {len(existing)} 个文件的系统页缓存，共 {fmt_bytes(total_bytes)}…",
            f"Sequentially warming OS page cache for {len(existing)} {label} ({fmt_bytes(total_bytes)} total)...",
        ),
    )
    t0 = time.perf_counter()
    done_bytes = 0
    skipped_bytes = 0
    # A fully resident cache can complete many files in one tick.
    milestone = max(1, math.ceil(len(existing) / 8))
    buf = bytearray(16 << 20)
    mv = memoryview(buf)
    for idx, p in enumerate(existing, 1):
        sz = p.stat().st_size
        pct = file_page_cache_pct(p)
        name = f"[{idx}/{len(existing)}] {p.parent.name}/{p.name}"
        if pct == 100.0:
            skipped_bytes += sz
            done_bytes += sz
            status = LOG.text("抽样页均已缓存，跳过", "Sampled pages resident, skipped")
        else:
            if pct is None:
                LOG.detail("WARMCACHE", name + LOG.text("  ·  无法确认缓存驻留率，顺序读取完整文件。",
                                                        "  ·  Residency unknown, reading the entire file."))
            fd = os.open(str(p), os.O_RDONLY)
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                read = 0
                while True:
                    n = os.readv(fd, [mv])
                    if not n:
                        break
                    read += n
                    done_bytes += n
                    LOG.activity(
                        "WARMCACHE", done_bytes, total_bytes, name, unit_bytes=True,
                        extra=LOG.text("已读取 ", "Read ") + fmt_bytes(done_bytes - skipped_bytes),
                    )
            finally:
                os.close(fd)
            if read != sz:
                raise OSError(f"File size changed during cache warmup: {p} ({read} of {sz} bytes)")
            status = LOG.text("已读取 ", "Read ") + fmt_bytes(read)
        report = LOG.progress if idx % milestone == 0 or idx == len(existing) else LOG.activity
        report("WARMCACHE", done_bytes, total_bytes, name, unit_bytes=True, extra=status)
    elapsed = time.perf_counter() - t0
    actual = done_bytes - skipped_bytes
    LOG.info(
        "WARMCACHE",
        LOG.text(
            f"页缓存预热完成，{len(existing)} 个文件，实际读取 {fmt_bytes(actual)}，"
            f"跳过 {fmt_bytes(skipped_bytes)}，用时 {fmt_duration(elapsed)}，吞吐 {fmt_rate(actual, elapsed)}。",
            f"Page cache ready for {len(existing)} files. Read {fmt_bytes(actual)}, "
            f"skipped {fmt_bytes(skipped_bytes)} in {fmt_duration(elapsed)} ({fmt_rate(actual, elapsed)}).",
        ),
    )
    return {"files": len(existing), "bytes": total_bytes, "elapsed_sec": round(elapsed, 2)}


class MappedSafetensorsFile:
    """Read-only MAP_SHARED file mapping of one .safetensors file for fork-inherited DMA H2D."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        self.data_base, self.header, self.f8 = read_safetensors_header(self.path)
        fd = os.open(str(self.path), os.O_RDONLY)
        try:
            self._mmap = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            if hasattr(self._mmap, "madvise") and hasattr(mmap, "MADV_SEQUENTIAL"):
                try:
                    self._mmap.madvise(mmap.MADV_SEQUENTIAL)
                except OSError:
                    pass
        finally:
            os.close(fd)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._array = np.frombuffer(self._mmap, dtype=np.uint8)
            self.tensor = torch.from_numpy(self._array)
        self.base_ptr = int(self.tensor.data_ptr())

    def tensor_span(self, name: str) -> tuple[int, int, tuple[int, ...], torch.dtype]:
        entry = self.header[name]
        start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        shape = tuple(int(d) for d in entry["shape"])
        dtype = safetensors_entry_dtype(name, entry, self.f8)
        if not 0 <= start <= end <= len(self._mmap) - self.data_base:
            raise ValueError(f"Invalid byte range for {name} in {self.path}")
        return self.base_ptr + self.data_base + start, end - start, shape, dtype

    def close(self) -> None:
        self.tensor = None  # type: ignore[assignment]
        self._array = None  # type: ignore[assignment]
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None  # type: ignore[assignment]


class MappedPrepackedFiles:
    """Own MAP_SHARED | PROT_READ mappings for shared_backbone + routed/<profile> before worker fork."""

    def __init__(self, prepacked_root: Path | str, topo: ExpertTopology) -> None:
        root = Path(prepacked_root).resolve()
        shared_dir = root / "shared_backbone"
        routed_dir = root / "routed" / backing_topology(topo).weight_profile
        self.topology = topo
        self.shared_dir = shared_dir
        self.routed_dir = routed_dir
        self.eplb_tables = _load_eplb_tables(routed_dir, topo)
        self.heads = MappedSafetensorsFile(shared_dir / "heads_and_engram.safetensors")
        self.backbone = MappedSafetensorsFile(shared_dir / "backbone_layers.safetensors")
        self.draft_shared = MappedSafetensorsFile(shared_dir / "draft_shared.safetensors")
        self.ranks = [MappedSafetensorsFile(routed_dir / f"rank{r}.safetensors") for r in range(WORLD_SIZE)]

    def inherited_host_tensors(self) -> tuple[Any, ...]:
        from pypto.runtime.distributed_runner import ReadOnlyHostTensor

        files = (self.heads, self.backbone, self.draft_shared, *self.ranks)
        return tuple(ReadOnlyHostTensor(f.tensor) for f in files)

    def page_cache_resident_pct(self) -> float | None:
        files = (self.heads, self.backbone, self.draft_shared, *self.ranks)
        weighted = 0.0
        total = 0
        for f in files:
            pct = file_page_cache_pct(f.path)
            if pct is None:
                return None
            sz = f.path.stat().st_size
            weighted += pct * sz
            total += sz
        return round(weighted / max(1, total), 1)

    def close(self) -> None:
        for f in (self.heads, self.backbone, self.draft_shared, *self.ranks):
            try:
                f.close()
            except Exception:
                pass


def _ep8_expert_spans(
    ranks: list[MappedSafetensorsFile],
    name: str,
    p2l: torch.Tensor,
    layers: int,
    shard_shape: tuple[int, ...],
    dtype: torch.dtype,
) -> list[list[tuple[int, int, int]]]:
    """Return (source pointer, byte count, destination offset) per rank for the shared EP8 profile."""
    stored_layers, world, slots = p2l.shape
    primaries = slots - 1
    if world != WORLD_SIZE or len(ranks) != world or primaries <= 0 or not 0 < layers <= stored_layers:
        raise ValueError(f"Invalid EP8 placement dimensions for {name}: {tuple(p2l.shape)}, {layers=}")
    # Native FP4 panels have a separate expert axis. Native E8M0 scales concatenate
    # each expert's packed K groups on axis 1 (stack_expert_scales, native_moe=True).
    sources = [file.tensor_span(name) for file in ranks]
    _, nbytes, shape, stored_dtype = sources[0]
    scales = name.endswith("_scale")
    if (
        len(shape) != (3 if scales else 4) or shape[0] != stored_layers or shape[1] % primaries
        or (not scales and shape[1] != primaries) or nbytes != math.prod(shape)
        or dtype != stored_dtype or dtype != (torch.float8_e8m0fnu if scales else torch.uint8)
        or any(span[1:] != sources[0][1:] for span in sources[1:])
    ):
        raise ValueError(f"Incompatible plain EP8 panels for {name}: {shape}, {stored_dtype}")
    # Decode can fold 256 consecutive FP4 rows into a wider panel. The prepack
    # already uses native panel order, so only the last two extents change.
    panel = shape[2:]
    if not scales and panel != shard_shape[-2:] and panel[0] % 256 == 0:
        panel = (panel[0] // 256, panel[1] * 256)
    expanded = (layers, slots * (shape[1] // primaries), *panel)
    if not name.startswith("draft_"):
        expanded = (layers * expanded[1], *expanded[2:])
    if expanded != shard_shape:
        raise ValueError(f"{name}: EP8 expansion gives {expanded}, expected {shard_shape}")

    layer_bytes = nbytes // stored_layers
    expert_bytes = layer_bytes // primaries
    logical_ids = torch.arange(world * primaries, dtype=p2l.dtype).reshape(world, primaries)
    if not torch.equal(p2l[:layers, :, :-1], logical_ids.expand(layers, -1, -1)):
        raise ValueError(f"{name}: EP8 primary order differs from the mapped rank files")
    spans: list[list[tuple[int, int, int]]] = [[] for _ in ranks]
    for layer, replicas in enumerate(p2l[:layers, :, -1].tolist()):
        src_offset = layer * layer_bytes
        dst_offset = layer * (layer_bytes + expert_bytes)
        for rank, logical_id in enumerate(replicas):
            source, local = divmod(logical_id, primaries)
            if not 0 <= source < world:
                raise ValueError(f"{name}: invalid replica expert {logical_id}")
            spans[rank].append((sources[rank][0] + src_offset, layer_bytes, dst_offset))
            replica = sources[source][0] + src_offset + local * expert_bytes
            spans[rank].append((replica, expert_bytes, dst_offset + layer_bytes))
    return spans


def _test_shared_ep8_weights() -> None:
    """Compare all rank uploads against logical expert selection, including flattened E8M0 groups."""
    from unittest.mock import Mock

    topo = resolve_expert_topology(8, True, eplb_max_replicas=4)
    assert backing_topology(topo) == resolve_expert_topology(8, False)
    for ep in (16, 32, 64):
        other = resolve_expert_topology(ep, True)
        assert backing_topology(other) == other
    tables = build_eplb_tables(topo, 3, 2)
    generator = torch.Generator().manual_seed(2198)
    for prefix in ("", "draft_"):
        p2l = tables[prefix + "eplb_p2l"]
        layers, world, slots = p2l.shape
        count = (slots - 1) * world
        # Exercise a second replica source rank as well as the default placement.
        p2l[1, :, -1] += slots - 1
        for key, extent in (("w1", (256, 2)), ("w1_scale", (4, 6)), ("w2_scale", (3, 8))):
            name = prefix + "routed_" + key
            scales = key.endswith("_scale")
            dtype = torch.float8_e8m0fnu if scales else torch.uint8
            raw = torch.randint(256, (layers, count, *extent), dtype=torch.uint8, generator=generator)
            shards = [shard.contiguous() for shard in raw.chunk(world, dim=1)]
            ranks = []
            for shard in shards:
                host = shard.flatten(1, 2) if scales else shard
                file = Mock()
                file.tensor_span.return_value = (host.data_ptr(), host.numel(), tuple(host.shape), dtype)
                ranks.append(file)
            for banks in (1, layers):
                panel = extent if banks == 1 else (1, 512)
                shape = (banks, slots * extent[0], extent[1]) if scales else (banks, slots, *panel)
                if not prefix:
                    shape = (shape[0] * shape[1], *shape[2:])
                spans = _ep8_expert_spans(ranks, name, p2l, banks, shape, dtype)
                for rank, copies in enumerate(spans):
                    actual = bytearray(math.prod(shape))
                    for src, size, offset in copies:
                        actual[offset:offset + size] = ctypes.string_at(src, size)
                    expected = raw[torch.arange(banks)[:, None], p2l[:banks, rank].long()]
                    assert actual == expected.numpy().tobytes()


class ResidentPrepackedWeights:
    """Rank-parallel NPU HBM loader with real-time per-stage & GB/s upload telemetry."""

    _CHUNK_BYTES = 128 << 20

    def __init__(
        self,
        worker: Any,
        prepacked_root: Path | str,
        topo: ExpertTopology,
        *,
        param_shapes: dict[str, tuple[int, ...]],
        param_dtypes: dict[str, torch.dtype],
        lm_head_tp: int = 8,
        weight_bank_size: int = 40,
        draft_weight_bank_size: int = 3,
        mapped_files: MappedPrepackedFiles | None = None,
    ) -> None:
        from safetensors import safe_open
        from pypto.runtime import StackedDeviceTensor
        from models.deepseek_v4_1_flash.quant import pack_bf16_nz

        self.worker = worker
        self._owned: list[tuple[int, Any]] = []
        self.tensors: dict[str, Any] = {}
        root = Path(prepacked_root)
        shared_dir = root / "shared_backbone"
        backing = backing_topology(topo)
        routed_dir = root / "routed" / backing.weight_profile
        if mapped_files is not None and mapped_files.topology != topo:
            raise ValueError("Mapped weights and requested expert topology differ")
        if backing != topo and mapped_files is None:
            raise ValueError("Shared EP8 EPLB weights require MappedPrepackedFiles before worker fork")
        eplb_data = mapped_files.eplb_tables if mapped_files is not None else _load_eplb_tables(routed_dir, topo)
        expanded_spans = {}
        if backing != topo:
            LOG.detail("WEIGHTS", LOG.text(
                f"复用 {backing.weight_profile}，按各层 EPLB 映射在每卡追加一个目标专家和一个草稿专家。",
                f"Using {backing.weight_profile} and adding one target and one draft replica per layer per rank.",
            ))
            for name, shape in param_shapes.items():
                if name.startswith(("routed_w", "draft_routed_w")):
                    draft = name.startswith("draft_")
                    expanded_spans[name] = _ep8_expert_spans(
                        mapped_files.ranks, name, eplb_data["draft_eplb_p2l" if draft else "eplb_p2l"],
                        draft_weight_bank_size if draft else weight_bank_size, tuple(shape[1:]), param_dtypes[name],
                    )
        t0 = time.perf_counter()

        # Pre-compute total bytes to upload across all 8 cards (excluding aliased tensors).
        aliased = {"draft_embedding_weight", "markov_lm_head_weight"}
        total_bytes_per_card = 0
        for name, shape in param_shapes.items():
            if name in aliased:
                continue
            elem_size = torch.empty((), dtype=param_dtypes[name]).element_size()
            total_bytes_per_card += int(torch.Size(shape[1:]).numel()) * elem_size
        total_8card_bytes = total_bytes_per_card * WORLD_SIZE
        uploaded_8card_bytes = 0
        phase_records: list[dict[str, Any]] = []
        mode_tag = "MAP_SHARED-DMA" if mapped_files is not None else "staged"
        cache_pct = mapped_files.page_cache_resident_pct() if mapped_files is not None else None
        cache_note = f", page_cache={cache_pct:.1f}%" if cache_pct is not None else ""

        LOG.info(
            "WEIGHTS",
            LOG.text(
                f"正在上传真实权重 {topo.weight_profile}（{mode_tag}{cache_note}），共 {len(param_shapes)} 个张量，"
                f"每卡 {fmt_gb(total_bytes_per_card)}，{WORLD_SIZE} 卡合计 {fmt_gb(total_8card_bytes)}。",
                f"Uploading real weights ({topo.weight_profile}, {mode_tag}{cache_note}): "
                f"{len(param_shapes)} tensors | {fmt_gb(total_bytes_per_card)}/card "
                f"({fmt_gb(total_8card_bytes)} across {WORLD_SIZE} cards)",
            ),
        )
        if cache_pct is not None and cache_pct < 80.0:
            LOG.info(
                "WEIGHTS",
                LOG.text(
                    f"权重文件仅有 {cache_pct:.1f}% 驻留在页缓存中。建议下次上板前先在 CPU 运行 "
                    "python scripts/v41_dspark_eval/eval.py prepare --skip-prepack --skip-compile --warm-cache",
                    f"Only {cache_pct:.1f}% of weight files are in the page cache. Before the next NPU job, run "
                    "python scripts/v41_dspark_eval/eval.py prepare --skip-prepack --skip-compile --warm-cache on CPU.",
                ),
            )

        simpler_w = worker._w
        chunk_bytes = self._CHUNK_BYTES
        rep_host_buf = simpler_w.create_buffer(chunk_bytes)
        rep_pool = ThreadPoolExecutor(max_workers=WORLD_SIZE)

        def _buf_for(shard: Any, rank: int) -> Any:
            ptr = shard.data_ptr() if callable(shard.data_ptr) else shard.data_ptr
            return worker._device_buffer(ptr, rank, "copy_to")

        def _ptr_of(shard: Any) -> int:
            return int(shard.data_ptr() if callable(shard.data_ptr) else shard.data_ptr)

        # Count completed copies across ranks. Phase telemetry keeps the exact tensor sizes.
        upload = LOG.transfer("WEIGHTS", total_8card_bytes, mode_tag, start_time=t0)

        def _copy_mapped_chunked(
            dst_ptr: int, src_ptr: int, nbytes: int, rank: int, name: str, *, dst_offset: int = 0,
        ) -> None:
            max_chunk = 256 << 20
            for off in range(0, nbytes, max_chunk):
                sz = min(max_chunk, nbytes - off)
                worker.copy_to(dst_ptr, src_ptr + off, sz, dst_offset=dst_offset + off, worker_id=rank)
                upload.advance(sz, f"{mode_tag}  ·  {name}")

        def _record_phase(label: str, zh_label: str, phase_bytes_8cards: int, phase_t0: float) -> None:
            nonlocal uploaded_8card_bytes
            dt = time.perf_counter() - phase_t0
            uploaded_8card_bytes += phase_bytes_8cards
            phase_records.append({
                "phase": label,
                "bytes_per_card": phase_bytes_8cards // WORLD_SIZE,
                "bytes_8cards": phase_bytes_8cards,
                "elapsed_sec": round(dt, 3),
                "agg_gib_per_s": round((phase_bytes_8cards / (1024.0 ** 3)) / max(dt, 1e-6), 2),
            })
            LOG.progress(
                "WEIGHTS",
                uploaded_8card_bytes,
                total_8card_bytes,
                LOG.text(zh_label, label),
                elapsed_sec=time.perf_counter() - t0,
                unit_bytes=True,
                extra=LOG.text("本阶段 ", "Stage ") + f"{fmt_duration(dt)} ({fmt_rate(phase_bytes_8cards, dt)})",
            )

        def _alloc_and_copy_replicated_tensor(name: str, src: torch.Tensor) -> int:
            if name not in param_shapes:
                return 0
            expected_shape = tuple(param_shapes[name])
            expected_dtype = param_dtypes[name]
            shard_shape = expected_shape[1:]
            t = src.contiguous()
            if t.dtype != expected_dtype:
                t = t.view(expected_dtype)
            t = t.reshape(shard_shape).contiguous()
            shards, dst_bufs = [], []
            for rank in range(WORLD_SIZE):
                s = worker.alloc_tensor(shard_shape, expected_dtype, worker_id=rank)
                self._owned.append((rank, s))
                shards.append(s)
                dst_bufs.append(_buf_for(s, rank))
            total = t.numel() * t.element_size()
            src_ptr = t.data_ptr()
            for off in range(0, total, chunk_bytes):
                n = min(chunk_bytes, total - off)
                ctypes.memmove(int(rep_host_buf.base), src_ptr + off, n)
                list(rep_pool.map(
                    lambda db, _o=off, _n=n: simpler_w.copy_to(db, rep_host_buf, dst_offset=_o, nbytes=_n),
                    dst_bufs,
                ))
                upload.advance(n * len(dst_bufs), name)
            self.tensors[name] = StackedDeviceTensor(tuple(shards), expected_shape, tuple(range(WORLD_SIZE)))
            return total * WORLD_SIZE

        def _stream_replicated_file(
            st_path: Path,
            mapped: MappedSafetensorsFile | None,
            allowed_names: set[str] | None = None,
            slice_leading: dict[str, int] | None = None,
        ) -> int:
            moved_8cards = 0
            if mapped is not None:
                for name in mapped.header:
                    if name not in param_shapes or (allowed_names is not None and name not in allowed_names):
                        continue
                    expected_shape = tuple(param_shapes[name])
                    expected_dtype = param_dtypes[name]
                    shard_shape = expected_shape[1:]
                    elem_size = torch.empty((), dtype=expected_dtype).element_size()
                    expected_bytes = int(torch.Size(shard_shape).numel()) * elem_size
                    src_ptr, stored_bytes, _sh, _dt = mapped.tensor_span(name)
                    if slice_leading and name in slice_leading:
                        if expected_bytes > stored_bytes:
                            raise ValueError(f"{name}: expected {expected_bytes}B > stored {stored_bytes}B")
                    elif expected_bytes != stored_bytes:
                        raise ValueError(f"{name}: expected {expected_bytes}B != stored {stored_bytes}B")
                    shards = []
                    for rank in range(WORLD_SIZE):
                        s = worker.alloc_tensor(shard_shape, expected_dtype, worker_id=rank)
                        self._owned.append((rank, s))
                        shards.append(s)
                    list(rep_pool.map(
                        lambda r, _sp=src_ptr, _eb=expected_bytes, _name=name: _copy_mapped_chunked(
                            _ptr_of(shards[r]), _sp, _eb, r, _name,
                        ),
                        range(WORLD_SIZE),
                    ))
                    self.tensors[name] = StackedDeviceTensor(tuple(shards), expected_shape, tuple(range(WORLD_SIZE)))
                    moved_8cards += expected_bytes * WORLD_SIZE
                return moved_8cards

            data_base, header, _f8 = read_safetensors_header(st_path)
            with st_path.open("rb", buffering=0) as f:
                for name, entry in header.items():
                    if name not in param_shapes or (allowed_names is not None and name not in allowed_names):
                        continue
                    expected_shape = tuple(param_shapes[name])
                    expected_dtype = param_dtypes[name]
                    shard_shape = expected_shape[1:]
                    elem_size = torch.empty((), dtype=expected_dtype).element_size()
                    expected_bytes = int(torch.Size(shard_shape).numel()) * elem_size
                    start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
                    stored_bytes = end - start
                    if slice_leading and name in slice_leading:
                        if expected_bytes > stored_bytes:
                            raise ValueError(f"{name}: expected {expected_bytes}B > stored {stored_bytes}B")
                    elif expected_bytes != stored_bytes:
                        raise ValueError(f"{name}: expected {expected_bytes}B != stored {stored_bytes}B")
                    shards, dst_bufs = [], []
                    for rank in range(WORLD_SIZE):
                        s = worker.alloc_tensor(shard_shape, expected_dtype, worker_id=rank)
                        self._owned.append((rank, s))
                        shards.append(s)
                        dst_bufs.append(_buf_for(s, rank))
                    stream_file_span_to_buffers(
                        f, data_base + start, expected_bytes, dst_bufs, simpler_w, rep_host_buf,
                        chunk_bytes, rep_pool, transfer=upload,
                    )
                    self.tensors[name] = StackedDeviceTensor(tuple(shards), expected_shape, tuple(range(WORLD_SIZE)))
                    moved_8cards += expected_bytes * WORLD_SIZE
            return moved_8cards

        try:
            # Phase 1: Heads, embeddings, final norm, Engram projection.
            pt = time.perf_counter()
            heads_path = shared_dir / "heads_and_engram.safetensors"
            b1 = _stream_replicated_file(
                heads_path,
                mapped_files.heads if mapped_files else None,
                allowed_names={
                    "target_embedding_weight", "final_norm_weight",
                    "engram_wkv", "engram_wkv_scale", "engram_weight",
                    "draft_main_proj_weight", "draft_main_proj_scale", "draft_main_norm_weight",
                    "markov_final_norm_weight", "markov_markov_w1", "markov_markov_w2", "markov_confidence_weight",
                },
            )
            if "draft_embedding_weight" in param_shapes and "target_embedding_weight" in self.tensors:
                self.tensors["draft_embedding_weight"] = self.tensors["target_embedding_weight"]
            _record_phase("[1/6] Embeddings, norms, Engram & Markov heads", "[1/6] 嵌入、归一化、Engram 与 Markov 头", b1, pt)

            # Phase 2: LM Head BF16-NZ sharded by TP.
            if "lm_head_weight" in param_shapes:
                pt = time.perf_counter()
                with safe_open(str(heads_path), framework="pt", device="cpu") as rd:
                    head_t = rd.get_tensor("lm_head_weight_t")
                vocab = head_t.shape[1]
                shard_cols = vocab // lm_head_tp
                expected_shape = tuple(param_shapes["lm_head_weight"])
                dev_shards, dst_bufs = [], []
                for rank in range(WORLD_SIZE):
                    s = worker.alloc_tensor(expected_shape[1:], torch.bfloat16, worker_id=rank)
                    self._owned.append((rank, s))
                    dev_shards.append(s)
                    dst_bufs.append(_buf_for(s, rank))
                b2 = 0
                for tp in range(lm_head_tp):
                    src_t = pack_bf16_nz(head_t[:, tp * shard_cols : (tp + 1) * shard_cols].contiguous()).reshape(expected_shape[1:]).contiguous()
                    target_bufs = [dst_bufs[r] for r in range(WORLD_SIZE) if r % lm_head_tp == tp]
                    total = src_t.numel() * src_t.element_size()
                    src_ptr = src_t.data_ptr()
                    for off in range(0, total, chunk_bytes):
                        n = min(chunk_bytes, total - off)
                        ctypes.memmove(int(rep_host_buf.base), src_ptr + off, n)
                        list(rep_pool.map(lambda db, _o=off, _n=n: simpler_w.copy_to(db, rep_host_buf, dst_offset=_o, nbytes=_n), target_bufs))
                        upload.advance(n * len(target_bufs), "LM-Head BF16-NZ")
                    b2 += total * len(target_bufs)
                    del src_t
                self.tensors["lm_head_weight"] = StackedDeviceTensor(tuple(dev_shards), expected_shape, tuple(range(WORLD_SIZE)))
                if "markov_lm_head_weight" in param_shapes:
                    self.tensors["markov_lm_head_weight"] = self.tensors["lm_head_weight"]
                del head_t
                head_label = f"[2/6] LM-Head BF16-NZ (TP={lm_head_tp})"
                _record_phase(head_label, head_label, b2, pt)

            # Phase 3: Shared target backbone layers.
            pt = time.perf_counter()
            bank_sliced = {
                k: weight_bank_size for k in (
                    "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_weight",
                    "kv_norm_weight", "attn_sink", "wo_a", "wo_a_scale", "wo_b", "wo_b_scale",
                    "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm_weight",
                    "shared_w1", "shared_w1_scale", "shared_w2", "shared_w2_scale",
                    "shared_w3", "shared_w3_scale", "wqkv",
                )
            } if weight_bank_size == 1 else None
            b3 = _stream_replicated_file(shared_dir / "backbone_layers.safetensors", mapped_files.backbone if mapped_files else None, slice_leading=bank_sliced)
            _record_phase(
                f"[3/6] Target backbone shared weights ({weight_bank_size} layers)",
                f"[3/6] 目标模型共享权重（{weight_bank_size} 层）", b3, pt,
            )

            # Phase 4: Drafter shared layers.
            pt = time.perf_counter()
            d_slice = {k: draft_weight_bank_size for k in param_shapes if k.startswith("draft_")} if draft_weight_bank_size == 1 else None
            b4 = _stream_replicated_file(shared_dir / "draft_shared.safetensors", mapped_files.draft_shared if mapped_files else None, slice_leading=d_slice)
            _record_phase(
                f"[4/6] Drafter shared weights ({draft_weight_bank_size} layers)",
                f"[4/6] 草稿模型共享权重（{draft_weight_bank_size} 层）", b4, pt,
            )

            # Phase 5: EPLB replica tables (real tables when EPLB ON; tiny zero placeholders when unified eval ABI runs EPLB OFF).
            pt = time.perf_counter()
            b5 = 0
            if topo.eplb:
                t_rows = weight_bank_size * topo.target_logical_experts
                d_rows = draft_weight_bank_size * topo.draft_logical_experts
                b5 += _alloc_and_copy_replicated_tensor("eplb_l2p", eplb_data["eplb_l2p"][:t_rows])
                b5 += _alloc_and_copy_replicated_tensor("eplb_rc", eplb_data["eplb_rc"][:t_rows])
                b5 += _alloc_and_copy_replicated_tensor("draft_eplb_l2p", eplb_data["draft_eplb_l2p"][:d_rows])
                b5 += _alloc_and_copy_replicated_tensor("draft_eplb_rc", eplb_data["draft_eplb_rc"][:d_rows])
                del eplb_data
                _record_phase("[5/6] EPLB replica lookup tables (active)", "[5/6] EPLB 副本映射表", b5, pt)
            else:
                for pname in ("eplb_l2p", "eplb_rc", "draft_eplb_l2p", "draft_eplb_rc"):
                    if pname in param_shapes:
                        b5 += _alloc_and_copy_replicated_tensor(pname, torch.zeros(param_shapes[pname][1:], dtype=param_dtypes[pname]))
                if b5 > 0:
                    _record_phase("[5/6] EPLB placeholder buffers (EPLB OFF)", "[5/6] EPLB 已关闭，分配占位缓冲区", b5, pt)

            # Phase 6: Rank-sharded gate & routed FP4 experts across all 8 cards in parallel.
            routed_groups = [
                ("Target Gate & Bias", "目标模型门控与偏置", ["gate_weight", "correction_bias"]),
                ("Target Routed FP4 W1", "目标模型路由专家 FP4 W1", ["routed_w1", "routed_w1_scale"]),
                ("Target Routed FP4 W2", "目标模型路由专家 FP4 W2", ["routed_w2", "routed_w2_scale"]),
                ("Target Routed FP4 W3", "目标模型路由专家 FP4 W3", ["routed_w3", "routed_w3_scale"]),
                ("Drafter Gate & Routed FP4", "草稿模型门控与路由专家 FP4", [
                    "draft_gate_weight", "draft_correction_bias",
                    "draft_routed_w1", "draft_routed_w1_scale",
                    "draft_routed_w2", "draft_routed_w2_scale",
                    "draft_routed_w3", "draft_routed_w3_scale",
                ]),
            ]
            all_routed_keys = [k for _, _, ks in routed_groups for k in ks if k in param_shapes]
            per_key_shards: dict[str, list[Any]] = {}
            per_key_bufs: dict[str, list[Any]] = {}
            for k in all_routed_keys:
                shard_shape = tuple(param_shapes[k][1:])
                dtype = param_dtypes[k]
                shards, bufs = [], []
                for rank in range(WORLD_SIZE):
                    s = worker.alloc_tensor(shard_shape, dtype, worker_id=rank)
                    self._owned.append((rank, s))
                    shards.append(s)
                    bufs.append(_buf_for(s, rank))
                per_key_shards[k] = shards
                per_key_bufs[k] = bufs

            for group_label, zh_label, group_keys in routed_groups:
                active_keys = [k for k in group_keys if k in param_shapes]
                if not active_keys:
                    continue
                pt = time.perf_counter()
                group_bytes_8cards = 0
                for k in active_keys:
                    elem_size = torch.empty((), dtype=param_dtypes[k]).element_size()
                    group_bytes_8cards += int(torch.Size(param_shapes[k][1:]).numel()) * elem_size * WORLD_SIZE

                if mapped_files is not None:
                    def _upload_group_mapped(rank: int, _keys: list[str] = active_keys) -> None:
                        mf = mapped_files.ranks[rank]
                        for k in _keys:
                            dst_ptr = _ptr_of(per_key_shards[k][rank])
                            if k in expanded_spans:
                                for src, size, offset in expanded_spans[k][rank]:
                                    _copy_mapped_chunked(dst_ptr, src, size, rank, k, dst_offset=offset)
                                continue
                            src_ptr, stored_bytes, _sh, _dt = mf.tensor_span(k)
                            elem_size = torch.empty((), dtype=param_dtypes[k]).element_size()
                            expected_bytes = int(torch.Size(param_shapes[k][1:]).numel()) * elem_size
                            if expected_bytes > stored_bytes:
                                raise ValueError(f"{k} rank{rank}: expected {expected_bytes}B > stored {stored_bytes}B")
                            _copy_mapped_chunked(dst_ptr, src_ptr, expected_bytes, rank, k)

                    list(rep_pool.map(_upload_group_mapped, range(WORLD_SIZE)))
                else:
                    routed_host_bufs = [rep_host_buf] + [simpler_w.create_buffer(chunk_bytes) for _ in range(WORLD_SIZE - 1)]
                    try:
                        def _upload_group_direct(rank: int, _keys: list[str] = active_keys) -> None:
                            hb = routed_host_bufs[rank]
                            rpath = routed_dir / f"rank{rank}.safetensors"
                            data_base, header, _f8 = read_safetensors_header(rpath)
                            with rpath.open("rb", buffering=0) as f:
                                for k in _keys:
                                    entry = header[k]
                                    start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
                                    elem_size = torch.empty((), dtype=param_dtypes[k]).element_size()
                                    expected_bytes = int(torch.Size(param_shapes[k][1:]).numel()) * elem_size
                                    if expected_bytes > (end - start):
                                        raise ValueError(f"{k} rank{rank}: expected {expected_bytes}B > stored {end - start}B")
                                    stream_file_span_to_buffers(
                                        f, data_base + start, expected_bytes, [per_key_bufs[k][rank]],
                                        simpler_w, hb, chunk_bytes, transfer=upload,
                                    )

                        list(rep_pool.map(_upload_group_direct, range(WORLD_SIZE)))
                    finally:
                        for hb in reversed(routed_host_bufs[1:]):
                            simpler_w.release_buffer(hb)

                for k in active_keys:
                    self.tensors[k] = StackedDeviceTensor(tuple(per_key_shards[k]), tuple(param_shapes[k]), tuple(range(WORLD_SIZE)))
                _record_phase(
                    f"[6/6] {group_label} (8 ranks parallel)", f"[6/6] {zh_label}（8 卡并行）",
                    group_bytes_8cards, pt,
                )

            total_elapsed = time.perf_counter() - t0
            self.telemetry = {
                "weight_profile": topo.weight_profile,
                "backing_weight_profile": backing.weight_profile,
                "transfer_mode": mode_tag,
                "tensor_count": len(self.tensors),
                "bytes_per_card": total_bytes_per_card,
                "total_bytes_8cards": total_8card_bytes,
                "elapsed_sec": round(total_elapsed, 3),
                "agg_gib_per_s": round((total_8card_bytes / (1024.0 ** 3)) / max(total_elapsed, 1e-6), 2),
                "per_card_gib_per_s": round((total_bytes_per_card / (1024.0 ** 3)) / max(total_elapsed, 1e-6), 2),
                "phases": phase_records,
            }
            LOG.info(
                "WEIGHTS",
                LOG.text(
                    f"已上传 {len(self.tensors)} 个权重张量（{mode_tag}），每卡 {fmt_gb(total_bytes_per_card)}，"
                    f"合计 {fmt_gb(total_8card_bytes)}，用时 {fmt_duration(total_elapsed)}。"
                    f"总带宽 {self.telemetry['agg_gib_per_s']:.2f} GiB/s，每卡 {self.telemetry['per_card_gib_per_s']:.2f} GiB/s。",
                    f"All {len(self.tensors)} resident weight tensors uploaded ({mode_tag}): "
                    f"{fmt_gb(total_bytes_per_card)}/card ({fmt_gb(total_8card_bytes)} total) in "
                    f"{fmt_duration(total_elapsed)} ({self.telemetry['agg_gib_per_s']:.2f} GiB/s agg, "
                    f"{self.telemetry['per_card_gib_per_s']:.2f} GiB/s/card)",
                ),
            )
        except BaseException:
            self.close()
            raise
        finally:
            rep_pool.shutdown(wait=True)
            simpler_w.release_buffer(rep_host_buf)

    def close(self) -> None:
        for rank, shard in reversed(self._owned):
            try:
                self.worker.free_tensor(shard, worker_id=rank)
            except Exception:
                pass
        self._owned.clear()
        self.tensors.clear()


# ---------------------------------------------------------------------------
# LZ4 + CRC32 KV-Cache Snapshot I/O & Non-Aliasing Batch Expander
# ---------------------------------------------------------------------------

_LZ4 = ctypes.CDLL(ctypes.util.find_library("lz4") or "liblz4.so.1")
_LZ4.LZ4_compressBound.argtypes = [ctypes.c_int]
_LZ4.LZ4_compressBound.restype = ctypes.c_int
_LZ4.LZ4_compress_fast.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_LZ4.LZ4_compress_fast.restype = ctypes.c_int
_LZ4.LZ4_decompress_safe.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
_LZ4.LZ4_decompress_safe.restype = ctypes.c_int


def _dtype_from_str(name: str) -> torch.dtype:
    table = {
        "torch.uint8": torch.uint8,
        "torch.int8": torch.int8,
        "torch.int16": torch.int16,
        "torch.int32": torch.int32,
        "torch.int64": torch.int64,
        "torch.float16": torch.float16,
        "torch.bfloat16": torch.bfloat16,
        "torch.float32": torch.float32,
        "torch.float8_e4m3fn": torch.float8_e4m3fn,
        "torch.float8_e8m0fnu": torch.float8_e8m0fnu,
    }
    if name not in table:
        raise ValueError(f"Unsupported snapshot dtype: {name!r}")
    return table[name]


def _shard_base_and_offset(shard: Any) -> tuple[int, int]:
    ptr = shard.data_ptr() if callable(shard.data_ptr) else shard.data_ptr
    byte_offset = int(getattr(shard, "byte_offset", 0))
    return int(ptr) - byte_offset, byte_offset


def _save_blocks(path: Path, nbytes: int, source_ptr_fn, transfer: _Transfer) -> int:
    bound = _LZ4.LZ4_compressBound(_BLOCK_BYTES)
    buf = ctypes.create_string_buffer(bound)
    view = memoryview(buf).cast("B")
    compressed_total = 0
    with path.open("wb") as f:
        for off in range(0, nbytes, _BLOCK_BYTES):
            size = min(_BLOCK_BYTES, nbytes - off)
            n = _LZ4.LZ4_compress_fast(source_ptr_fn(off, size), buf, size, bound, 2)
            if n <= 0:
                raise RuntimeError(f"LZ4 block compression failed for {path}")
            section = view[:n]
            f.write(_HDR.pack(n, zlib.crc32(section)))
            f.write(section)
            compressed_total += _HDR.size + n
            transfer.advance(size)
    return compressed_total


def _restore_blocks(path: Path, nbytes: int, target_ptr_fn, after_fn, transfer: _Transfer | None = None) -> int:
    blocks_checked = 0
    with path.open("rb") as f:
        for off in range(0, nbytes, _BLOCK_BYTES):
            size = min(_BLOCK_BYTES, nbytes - off)
            hdr = f.read(_HDR.size)
            if len(hdr) != _HDR.size:
                raise EOFError(f"Truncated LZ4 header in {path}")
            n, checksum = _HDR.unpack(hdr)
            if n > _LZ4.LZ4_compressBound(size):
                raise ValueError(f"Invalid LZ4 block length {n} in {path}")
            data = f.read(n)
            if len(data) != n or zlib.crc32(data) != checksum:
                raise ValueError(f"CRC32 mismatch / corrupted block in {path}")
            got = _LZ4.LZ4_decompress_safe(ctypes.c_char_p(data), target_ptr_fn(off), n, size)
            if got != size:
                raise ValueError(f"Decompressed {got} bytes != expected {size} in {path}")
            after_fn(off, size)
            blocks_checked += 1
            if transfer is not None:
                transfer.advance(size)
        if f.read(1):
            raise ValueError(f"Unexpected trailing bytes in {path}")
    return blocks_checked


def _tensor_layout(t: Any) -> dict[str, Any]:
    if isinstance(t, torch.Tensor):
        if t.device.type != "cpu" or not t.is_contiguous():
            raise ValueError("Expected contiguous CPU tensor")
        return {
            "storage": "host",
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "bytes": int(t.numel() * t.element_size()),
        }
    return {
        "storage": "device_stacked",
        "shape": list(t.full_shape),
        "dtype": str(t.dtype),
        "bytes": sum(int(s.nbytes) for s in t.shards),
        "shards": [
            {
                "worker": int(w),
                "shape": list(s.shape),
                "dtype": str(s.dtype),
                "bytes": int(s.nbytes),
                "view_offset": int(getattr(s, "byte_offset", 0)),
            }
            for s, w in zip(t.shards, t.worker_ids, strict=True)
        ],
    }


def save_tensor_lz4(path_prefix: Path, tensor: Any, worker: Any = None) -> dict[str, Any]:
    path_prefix = Path(path_prefix)
    path_prefix.parent.mkdir(parents=True, exist_ok=True)
    layout = _tensor_layout(tensor)
    label = LOG.text("压缩并写入 ", "Compressing and writing ") + path_prefix.name
    transfer = LOG.transfer("KVBLOCKS", layout["bytes"], label)
    if layout["storage"] == "host":
        _save_blocks(
            path_prefix.with_suffix(".lz4b"), layout["bytes"], lambda off, _s: tensor.data_ptr() + off, transfer,
        )
        return layout
    if worker is None:
        raise ValueError("Saving a StackedDeviceTensor requires an open DistributedWorker")

    def _save_shard(shard_and_id):
        shard, w = shard_and_id
        staging = ctypes.create_string_buffer(_BLOCK_BYTES)
        mem = ctypes.addressof(staging)
        base, view_off = _shard_base_and_offset(shard)

        def _copy_block(off: int, size: int) -> int:
            worker.copy_from(mem, base, size, src_offset=view_off + off, worker_id=w)
            return mem

        return _save_blocks(path_prefix.with_suffix(f".rank{w}.lz4b"), int(shard.nbytes), _copy_block, transfer)

    with ThreadPoolExecutor(max_workers=min(4, len(tensor.shards))) as pool:
        compressed_sizes = list(pool.map(_save_shard, zip(tensor.shards, tensor.worker_ids, strict=True)))
    layout["compressed_bytes"] = int(sum(compressed_sizes))
    return layout


def load_rank_shard_to_cpu(
    path_prefix: Path, layout: dict[str, Any], rank: int, *, transfer: _Transfer | None = None,
) -> torch.Tensor:
    path_prefix = Path(path_prefix)
    dtype = _dtype_from_str(layout["dtype"])
    if layout["storage"] == "host":
        full = torch.empty(tuple(layout["shape"]), dtype=dtype)
        _restore_blocks(path_prefix.with_suffix(".lz4b"), layout["bytes"], lambda off: full.data_ptr() + off, lambda _o, _n: None)
        return full[rank].contiguous()
    shard_meta = next(s for s in layout["shards"] if int(s["worker"]) == rank)
    out = torch.empty(tuple(shard_meta["shape"]), dtype=dtype)
    _restore_blocks(
        path_prefix.with_suffix(f".rank{rank}.lz4b"), int(shard_meta["bytes"]),
        lambda off: out.data_ptr() + off, lambda _o, _n: None, transfer,
    )
    return out


def restore_tensor_lz4_exact(path_prefix: Path, tensor: Any, layout: dict[str, Any], worker: Any = None) -> int:
    """Restore an exact-shape StackedDeviceTensor or host tensor with full CRC32 verification."""
    path_prefix = Path(path_prefix)
    actual = _tensor_layout(tensor)
    if actual["shape"] != layout["shape"] or actual["dtype"] != layout["dtype"]:
        raise ValueError(f"Layout mismatch for {path_prefix}: actual={actual['shape']}/{actual['dtype']} vs saved={layout['shape']}/{layout['dtype']}")
    if actual["storage"] == "host":
        if layout["storage"] == "host":
            return _restore_blocks(path_prefix.with_suffix(".lz4b"), layout["bytes"], lambda off: tensor.data_ptr() + off, lambda _o, _n: None)
        for r in range(actual["shape"][0]):
            tensor[r].copy_(load_rank_shard_to_cpu(path_prefix, layout, r))
        return actual["shape"][0]
    if worker is None:
        raise ValueError("Restoring to a StackedDeviceTensor requires an open DistributedWorker")
    if layout["storage"] == "host":
        full = torch.empty(tuple(layout["shape"]), dtype=_dtype_from_str(layout["dtype"]))
        blocks = _restore_blocks(path_prefix.with_suffix(".lz4b"), layout["bytes"], lambda off: full.data_ptr() + off, lambda _o, _n: None)
        for shard, w in zip(tensor.shards, tensor.worker_ids, strict=True):
            base, view_off = _shard_base_and_offset(shard)
            src = full[w].contiguous()
            worker.copy_to(base, src.data_ptr(), src.numel() * src.element_size(), dst_offset=view_off, worker_id=w)
        return blocks

    label = LOG.text("校验并恢复 ", "Verifying and restoring ") + path_prefix.name
    transfer = LOG.transfer("KVBLOCKS", actual["bytes"], label)

    def _restore_shard(shard_and_id):
        shard, w = shard_and_id
        staging = ctypes.create_string_buffer(_BLOCK_BYTES)
        mem = ctypes.addressof(staging)
        base, view_off = _shard_base_and_offset(shard)
        return _restore_blocks(
            path_prefix.with_suffix(f".rank{w}.lz4b"),
            int(shard.nbytes),
            lambda _off: mem,
            lambda off, size: worker.copy_to(base, mem, size, dst_offset=view_off + off, worker_id=w),
            transfer,
        )

    with ThreadPoolExecutor(max_workers=min(4, len(tensor.shards))) as pool:
        counts = list(pool.map(_restore_shard, zip(tensor.shards, tensor.worker_ids, strict=True)))
    return int(sum(counts))


def copy_stacked_to_cpu(tensor: Any, worker: Any) -> torch.Tensor:
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().contiguous()
    out = torch.empty(tuple(tensor.full_shape), dtype=tensor.dtype)
    for shard, w in zip(tensor.shards, tensor.worker_ids, strict=True):
        base, view_off = _shard_base_and_offset(shard)
        dst = out[w]
        worker.copy_from(dst.data_ptr(), base, int(shard.nbytes), src_offset=view_off, worker_id=w)
    return out


def copy_cpu_to_stacked(src: torch.Tensor, dst_stacked: Any, worker: Any) -> None:
    src = src.contiguous()
    simpler_w = getattr(worker, "_w", None)
    if simpler_w is not None and hasattr(worker, "_device_buffer"):
        chunk_bytes = 64 << 20
        max_shard = max(int(s.nbytes) for s in dst_stacked.shards)
        buf_size = min(chunk_bytes, max(1, max_shard))
        host_buf = simpler_w.create_buffer(buf_size)
        try:
            for shard, w in zip(dst_stacked.shards, dst_stacked.worker_ids, strict=True):
                base, view_off = _shard_base_and_offset(shard)
                dst_buf = worker._device_buffer(base, w, "copy_to")
                chunk = src[w].contiguous()
                total = chunk.numel() * chunk.element_size()
                src_ptr = chunk.data_ptr()
                for off in range(0, total, buf_size):
                    n = min(buf_size, total - off)
                    ctypes.memmove(int(host_buf.base), src_ptr + off, n)
                    simpler_w.copy_to(dst_buf, host_buf, dst_offset=view_off + off, nbytes=n)
        finally:
            simpler_w.release_buffer(host_buf)
        return
    for shard, w in zip(dst_stacked.shards, dst_stacked.worker_ids, strict=True):
        base, view_off = _shard_base_and_offset(shard)
        chunk = src[w].contiguous()
        worker.copy_to(base, chunk.data_ptr(), chunk.numel() * chunk.element_size(), dst_offset=view_off, worker_id=w)


def save_full_snapshot(
    snapshot_dir: Path | str,
    *,
    worker: Any,
    cache_pools: dict[str, Any],
    device_state: dict[str, Any],
    host_meta: dict[str, Any],
    pool_geometry: dict[str, Any],
    extra_manifest: dict[str, Any] | None = None,
) -> Path:
    """Persist all 6 KV cache pools (LZ4+CRC32), 6 DSpark state tensors, and host metadata."""
    t0 = time.perf_counter()
    out_dir = Path(snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pools_dir = out_dir / "pools"
    pools_dir.mkdir(exist_ok=True)

    pool_layouts: dict[str, Any] = {}
    total_raw, total_cmp = 0, 0
    for idx, name in enumerate(CACHE_POOL_NAMES, 1):
        if name not in cache_pools:
            raise KeyError(f"Missing required cache pool: {name}")
        pt = time.perf_counter()
        layout = save_tensor_lz4(pools_dir / name, cache_pools[name], worker=worker)
        pool_layouts[name] = layout
        raw_b = int(layout["bytes"])
        cmp_b = int(layout.get("compressed_bytes", raw_b))
        total_raw += raw_b
        total_cmp += cmp_b
        ratio = raw_b / max(1, cmp_b)
        LOG.info(
            "KVCACHE",
            LOG.text(
                f"[{idx}/{len(CACHE_POOL_NAMES)}] 已保存 {name}  |  形状 {layout['shape']}  |  "
                f"原始 {fmt_gb(raw_b)}，LZ4 压缩后 {fmt_gb(cmp_b)}（{ratio:.2f} 倍），用时 {fmt_duration(time.perf_counter() - pt)}。",
                f"Saved pool [{idx}/{len(CACHE_POOL_NAMES)}] {name}: shape={layout['shape']} | "
                f"raw={fmt_gb(raw_b)} -> lz4={fmt_gb(cmp_b)} ({ratio:.2f}x) in {fmt_duration(time.perf_counter() - pt)}",
            ),
        )

    state_cpu = {name: copy_stacked_to_cpu(device_state[name], worker) for name in DEVICE_STATE_NAMES}
    torch.save(state_cpu, out_dir / "dspark_state.pt")
    torch.save(host_meta, out_dir / "host_meta.pt")

    manifest = {
        "format": "v41_dspark_snapshot_v1",
        "world_size": WORLD_SIZE,
        "pool_geometry": pool_geometry,
        "pool_layouts": pool_layouts,
        **(extra_manifest or {}),
    }
    save_json(out_dir / "manifest.json", manifest)
    LOG.info(
        "KVCACHE",
        LOG.text(
            f"快照已保存至 {out_dir}  |  原始 {fmt_gb(total_raw)}，压缩后 {fmt_gb(total_cmp)}"
            f"（{total_raw / max(1, total_cmp):.2f} 倍），用时 {fmt_duration(time.perf_counter() - t0)}。",
            f"Snapshot complete -> {out_dir} | total raw={fmt_gb(total_raw)}, compressed={fmt_gb(total_cmp)} "
            f"({total_raw / max(1, total_cmp):.2f}x) in {fmt_duration(time.perf_counter() - t0)}",
        ),
    )
    return out_dir


def load_snapshot_metadata(snapshot_dir: Path | str) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, Any]]:
    sdir = Path(snapshot_dir)
    manifest = load_json(sdir / "manifest.json")
    dspark_state = torch.load(sdir / "dspark_state.pt", map_location="cpu", weights_only=True)
    host_meta = torch.load(sdir / "host_meta.pt", map_location="cpu", weights_only=True)
    return manifest, dspark_state, host_meta


@dataclass
class ExpandedBatchPlan:
    """Non-aliasing expanded host tables, state tensors, and pool capacities for target_batch/rank."""

    target_batch: int
    compiled_batch: int
    window_pages_per_source: int
    c2a_pages_per_source: int
    c1a_pages_per_source: int
    state_slots_per_source: int
    draft_blocks_per_layer: int
    req_window_pages: int
    req_c2a_pages: int
    req_c1a_pages: int
    req_draft_pages: int
    max_seq_len: int
    slot_ids: torch.Tensor
    generations: torch.Tensor
    target_window_table: torch.Tensor
    target_c2a_table: torch.Tensor
    target_c1a_table: torch.Tensor
    c2a_index_block_table: torch.Tensor
    c1a_index_block_table: torch.Tensor
    state_block_table: torch.Tensor
    draft_table: torch.Tensor
    sampling_temperatures: torch.Tensor
    sampling_top_ps: torch.Tensor
    sampling_seeds: torch.Tensor
    state_tokens: torch.Tensor
    state_meta: torch.Tensor
    mtp_token_ids_pool: torch.Tensor
    mtp_confidence_pool: torch.Tensor
    mtp_logprobs_index_pool: torch.Tensor
    mtp_logprobs_pool: torch.Tensor
    src_req_indices: list[list[int]]
    src_window_table: torch.Tensor
    src_c2a_table: torch.Tensor
    src_c1a_table: torch.Tensor
    src_state_block_table: torch.Tensor
    src_draft_table: torch.Tensor
    source_active_per_rank: int = 1
    source_max_anchor: int = 0


def build_expanded_batch_plan(
    manifest: dict[str, Any],
    dspark_state: dict[str, torch.Tensor],
    host_meta: dict[str, Any],
    *,
    target_per_rank_batch: int,
    compiled_per_rank_batch: int | None = None,
    extra_decode_steps: int = 32,
) -> ExpandedBatchPlan:
    """Expand a dumped real snapshot to ``target_per_rank_batch`` with distinct physical blocks."""
    src_slot_ids = host_meta["slot_ids"].to(torch.int32)
    src_win = host_meta["target_window_table"].to(torch.int32)
    src_c2a = host_meta["target_c2a_table"].to(torch.int32)
    src_c1a = host_meta["target_c1a_table"].to(torch.int32)
    src_state_bt = host_meta["state_block_table"].to(torch.int32)
    src_draft = host_meta["draft_table"].to(torch.int32)
    src_temps = host_meta["sampling_temperatures"].to(torch.float32)
    src_top_ps = host_meta["sampling_top_ps"].to(torch.float32)
    src_seeds = host_meta["sampling_seeds"].to(torch.int64)

    src_tokens = dspark_state["state_tokens"].to(torch.int64)
    src_meta = dspark_state["state_meta"].to(torch.int32)
    src_mtp_ids = dspark_state["mtp_token_ids_pool"].to(torch.int32)
    src_mtp_conf = dspark_state["mtp_confidence_pool"].to(torch.float32)
    src_mtp_idx = dspark_state["mtp_logprobs_index_pool"].to(torch.int32)
    src_mtp_lp = dspark_state["mtp_logprobs_pool"].to(torch.float32)

    world = int(src_slot_ids.shape[0])
    assert world == WORLD_SIZE

    active_per_rank: list[list[int]] = []
    max_anchor = 0
    for r in range(world):
        active = []
        for req in range(src_slot_ids.shape[1]):
            slot = int(src_slot_ids[r, req].item())
            if slot >= 0 and int(src_meta[r, slot, STATE_VALID].item()) == 1:
                active.append(req)
                max_anchor = max(max_anchor, int(src_meta[r, slot, STATE_ANCHOR].item()))
        if not active:
            raise ValueError(f"Snapshot has no valid active requests on rank {r}")
        active_per_rank.append(active)

    headroom_tokens = (extra_decode_steps + 4) * 4 + BLOCK_SIZE
    target_limit = max(int(manifest["pool_geometry"].get("max_seq_len", 0)), max_anchor + headroom_tokens)
    target_limit = ((target_limit + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
    req_prefix_pages = (target_limit + BLOCK_SIZE - 1) // BLOCK_SIZE
    req_win_pages = max(int(src_win.shape[-1]), 3)
    req_c2a_pages = max(int(src_c2a.shape[-1]), req_prefix_pages)
    req_c1a_pages = max(int(src_c1a.shape[-1]), req_prefix_pages)
    req_draft_pages = max(int(src_draft.shape[-1]), 3)

    B = target_per_rank_batch
    B_tbl = compiled_per_rank_batch if compiled_per_rank_batch is not None else B
    if not 1 <= B <= B_tbl or (B_tbl > 64 and B_tbl not in NATIVE_LARGE_BATCHES):
        raise ValueError(f"Invalid active/compiled requests per card: {B}/{B_tbl}")
    win_pages_per_src = B * req_win_pages + 1
    c2a_pages_per_src = B * req_c2a_pages + 1
    c1a_pages_per_src = B * req_c1a_pages + 1
    state_slots_per_src = B + 1
    draft_blocks_per_layer = B * req_draft_pages + 1

    slot_ids = torch.full((world, B_tbl), -1, dtype=torch.int32)
    slot_ids[:, :B] = torch.arange(B, dtype=torch.int32).unsqueeze(0)
    generations = torch.zeros((world, B_tbl), dtype=torch.int32)
    generations[:, :B] = 1
    win_table = torch.full((world, B_tbl, req_win_pages), win_pages_per_src - 1, dtype=torch.int32)
    c2a_table = torch.full((world, B_tbl, req_c2a_pages), c2a_pages_per_src - 1, dtype=torch.int32)
    c1a_table = torch.full((world, B_tbl, req_c1a_pages), c1a_pages_per_src - 1, dtype=torch.int32)
    state_bt = torch.full((world, B_tbl, 1), state_slots_per_src - 1, dtype=torch.int32)
    state_bt[:, :B, 0] = torch.arange(B, dtype=torch.int32).unsqueeze(0)
    draft_table = torch.full((world, N_DRAFT_LAYERS, B_tbl, req_draft_pages), draft_blocks_per_layer - 1, dtype=torch.int32)
    temps = torch.full((world, B_tbl), 0.3, dtype=torch.float32)
    top_ps = torch.full((world, B_tbl), 0.95, dtype=torch.float32)
    seeds = torch.zeros((world, B_tbl), dtype=torch.int64)

    new_tokens = torch.zeros((world, B_tbl, src_tokens.shape[-1]), dtype=torch.int64)
    new_meta = torch.zeros((world, B_tbl, src_meta.shape[-1]), dtype=torch.int32)
    # Keep the serving snapshot's reserved rows. Each active request below
    # receives all three proposal rows from its own source slot.
    pool_rows = max(MIN_MTP_SLOTS, B_tbl + 1) * DSPARK_SPEC_TOKENS

    def resize_pool(src: torch.Tensor) -> torch.Tensor:
        if src.shape[0] != world or src.shape[1] < (max_slot + 2) * DSPARK_SPEC_TOKENS:
            raise ValueError("Snapshot MTP pool does not cover every source slot")
        dst = src.new_empty((world, pool_rows, *src.shape[2:]))
        rows = min(src.shape[1], pool_rows)
        dst[:, :rows].copy_(src[:, :rows])
        if rows < pool_rows:
            dst[:, rows:].copy_(src[:, :1].expand_as(dst[:, rows:]))
        return dst

    max_slot = int(src_slot_ids.max())
    new_mtp_ids = resize_pool(src_mtp_ids)
    new_mtp_conf = resize_pool(src_mtp_conf)
    new_mtp_idx = resize_pool(src_mtp_idx)
    new_mtp_lp = resize_pool(src_mtp_lp)

    src_req_indices: list[list[int]] = []
    for r in range(world):
        avail = active_per_rank[r]
        rank_map = []
        for req in range(B):
            src_req = avail[req % len(avail)]
            src_slot = int(src_slot_ids[r, src_req].item())
            rank_map.append(src_req)

            win_table[r, req] = torch.arange(req * req_win_pages, (req + 1) * req_win_pages, dtype=torch.int32)
            c2a_table[r, req] = torch.arange(req * req_c2a_pages, (req + 1) * req_c2a_pages, dtype=torch.int32)
            c1a_table[r, req] = torch.arange(req * req_c1a_pages, (req + 1) * req_c1a_pages, dtype=torch.int32)
            for dl in range(N_DRAFT_LAYERS):
                draft_table[r, dl, req] = torch.arange(req * req_draft_pages, (req + 1) * req_draft_pages, dtype=torch.int32)

            temps[r, req] = src_temps[r, src_req]
            top_ps[r, req] = src_top_ps[r, src_req]
            seeds[r, req] = src_seeds[r, src_req] + req

            new_tokens[r, req].copy_(src_tokens[r, src_slot])
            new_meta[r, req].copy_(src_meta[r, src_slot])
            new_meta[r, req, STATE_VALID] = 1
            new_meta[r, req, STATE_GENERATION] = 1
            new_meta[r, req, STATE_LIMIT] = target_limit

            src_pool_row = (src_slot + 1) * DSPARK_SPEC_TOKENS
            dst_pool_row = (req + 1) * DSPARK_SPEC_TOKENS
            s_slice = slice(src_pool_row, src_pool_row + DSPARK_SPEC_TOKENS)
            d_slice = slice(dst_pool_row, dst_pool_row + DSPARK_SPEC_TOKENS)
            new_mtp_ids[r, d_slice].copy_(src_mtp_ids[r, s_slice])
            new_mtp_conf[r, d_slice].copy_(src_mtp_conf[r, s_slice])
            new_mtp_idx[r, d_slice].copy_(src_mtp_idx[r, s_slice])
            new_mtp_lp[r, d_slice].copy_(src_mtp_lp[r, s_slice])
        src_req_indices.append(rank_map)

    return ExpandedBatchPlan(
        target_batch=B,
        compiled_batch=B_tbl,
        window_pages_per_source=win_pages_per_src,
        c2a_pages_per_source=c2a_pages_per_src,
        c1a_pages_per_source=c1a_pages_per_src,
        state_slots_per_source=state_slots_per_src,
        draft_blocks_per_layer=draft_blocks_per_layer,
        req_window_pages=req_win_pages,
        req_c2a_pages=req_c2a_pages,
        req_c1a_pages=req_c1a_pages,
        req_draft_pages=req_draft_pages,
        max_seq_len=target_limit,
        slot_ids=slot_ids,
        generations=generations,
        target_window_table=win_table,
        target_c2a_table=c2a_table,
        target_c1a_table=c1a_table,
        c2a_index_block_table=c2a_table.clone(),
        c1a_index_block_table=c1a_table.clone(),
        state_block_table=state_bt,
        draft_table=draft_table,
        sampling_temperatures=temps,
        sampling_top_ps=top_ps,
        sampling_seeds=seeds,
        state_tokens=new_tokens,
        state_meta=new_meta,
        mtp_token_ids_pool=new_mtp_ids,
        mtp_confidence_pool=new_mtp_conf,
        mtp_logprobs_index_pool=new_mtp_idx,
        mtp_logprobs_pool=new_mtp_lp,
        src_req_indices=src_req_indices,
        src_window_table=src_win,
        src_c2a_table=src_c2a,
        src_c1a_table=src_c1a,
        src_state_block_table=src_state_bt,
        src_draft_table=src_draft,
        source_active_per_rank=len(active_per_rank[0]),
        source_max_anchor=max_anchor,
    )


def _init_quantized_zeros(buf: torch.Tensor, *, compressed: bool) -> torch.Tensor:
    buf.zero_()
    try:
        from models.deepseek_v4_1_flash.quant import unpack_quantized_cache

        _, factors = unpack_quantized_cache(buf, compressed)
        factors.fill_(1)
    except Exception:
        pass
    return buf


def _pack_kv_pages(
    source: torch.Tensor, page_ids: torch.Tensor, page_count: int, empty_page: torch.Tensor,
) -> torch.Tensor:
    """Return a contiguous byte row per logical page, including both storage units of a C1A page."""
    pages = source.view(torch.uint8).reshape(-1, empty_page.nbytes)
    ids = page_ids[:page_count].long()
    if ids.numel() == page_count:
        start = int(ids[0])
        if 0 <= start <= len(pages) - page_count and bool((ids.diff() == 1).all()):
            return pages.narrow(0, start, page_count)
    valid = (ids >= 0) & (ids < len(pages))
    if ids.numel() == page_count and bool(valid.all()):
        return pages.index_select(0, ids)
    # Preserve the pool's quantized zero representation for holes and extra decode headroom.
    packed = empty_page.view(torch.uint8).reshape(1, -1).expand(page_count, -1).clone()
    packed.index_copy_(0, valid.nonzero().flatten(), pages.index_select(0, ids[valid]))
    return packed


def _test_kv_page_copy() -> None:
    """Compare packed bytes with the original page-by-page gather for C2A and C1A."""
    for units in (1, 2):
        for dtype in (torch.uint8, torch.float8_e8m0fnu):
            src = torch.arange(8 * units * 16, dtype=torch.uint8).view(dtype).reshape(8 * units, 2, 8)
            pad = torch.full((units, 2, 8), 127, dtype=torch.uint8).view(dtype)
            for ids, count in (([2, 3, 4], 3), ([5, 0, 7, 0], 4), ([1, -1, 8, 4], 6), ([6, 7, 0], 2)):
                table = torch.tensor(ids, dtype=torch.int32).repeat_interleave(2)[::2]
                actual = _pack_kv_pages(src, table, count, pad)
                expected = pad.view(torch.uint8).repeat(count, 1, 1)
                for page, block in enumerate(ids[:count]):
                    if 0 <= block < 8:
                        expected[page * units:(page + 1) * units].copy_(
                            src[block * units:(block + 1) * units].view(torch.uint8)
                        )
                assert actual.is_contiguous() and torch.equal(actual, expected.reshape(count, -1))
            contiguous = _pack_kv_pages(src, torch.tensor([6, 7]), 2, pad)
            assert contiguous.data_ptr() == src[6 * units].data_ptr()


def restore_expanded_pools_to_device(
    snapshot_dir: Path | str,
    manifest: dict[str, Any],
    plan: ExpandedBatchPlan,
    dst_pools: dict[str, Any],
    worker: Any,
) -> dict[str, Any]:
    """Stream-expand saved KV pools into target_batch device pools without physical page aliasing.

    Emits per-pool progress logs (CRC32 verified, HBM GiB/card, bandwidth) and returns telemetry.
    """
    t0 = time.perf_counter()
    pools_dir = Path(snapshot_dir) / "pools"
    geom = manifest["pool_geometry"]
    layouts = manifest["pool_layouts"]
    src_win_per_src = int(geom["window_pages_per_source"])
    src_c2a_per_src = int(geom["c2a_pages_per_source"])
    src_c1a_per_src = int(geom["c1a_pages_per_source"])
    src_state_per_src = int(geom["state_slots_per_source"])
    src_draft_blocks = int(geom["draft_blocks_per_layer"])

    dst_win_per_src = plan.window_pages_per_source
    dst_c2a_per_src = plan.c2a_pages_per_source
    dst_c1a_per_src = plan.c1a_pages_per_source
    dst_state_per_src = plan.state_slots_per_source
    dst_draft_blocks = plan.draft_blocks_per_layer

    pool_bytes_per_card = {
        name: int(dst_pools[name].shards[0].nbytes) for name in CACHE_POOL_NAMES
    }
    total_kv_per_card = sum(pool_bytes_per_card.values())
    total_kv_8cards = total_kv_per_card * WORLD_SIZE

    LOG.info(
        "KVCACHE",
        LOG.text(
            f"扩展真实 KV 快照，每卡 {plan.source_active_per_rank} → {plan.target_batch} 个请求，"
            f"全局 {plan.target_batch * WORLD_SIZE} 个请求，各自使用独立物理页。"
            f"起始位置 {plan.source_max_anchor:,}，最大序列长度 {plan.max_seq_len:,}。"
            f"6 个缓存池每卡占用 {fmt_gb(total_kv_per_card)}，合计 {fmt_gb(total_kv_8cards)}。",
            f"Expanding real KV snapshot -> per-rank B={plan.target_batch} (global B={plan.target_batch * WORLD_SIZE}, "
            f"zero physical page aliasing) | source B/rank={plan.source_active_per_rank}, anchor={plan.source_max_anchor:,} tokens, "
            f"max_seq={plan.max_seq_len:,} | 6 pools = {fmt_gb(total_kv_per_card)}/card ({fmt_gb(total_kv_8cards)} total)",
        ),
    )
    LOG.info(
        "KVCACHE",
        LOG.text(
            f"页分配  |  窗口每层 {dst_win_per_src} 页，每请求 {plan.req_window_pages} 页  |  "
            f"C2A 每源 {dst_c2a_per_src} 页，每请求 {plan.req_c2a_pages} 页  |  "
            f"C1A 每源 {dst_c1a_per_src} 页，每请求 {plan.req_c1a_pages} 页  |  "
            f"状态每源 {dst_state_per_src} 页，草稿模型每层 {dst_draft_blocks} 页",
            f"Page geometry: window={dst_win_per_src}/layer ({plan.req_window_pages}/req), "
            f"c2a={dst_c2a_per_src}/src ({plan.req_c2a_pages}/req), "
            f"c1a={dst_c1a_per_src}/src ({plan.req_c1a_pages}/req), "
            f"state={dst_state_per_src}/src, draft={dst_draft_blocks}/layer",
        ),
    )

    simpler_w = getattr(worker, "_w", None)
    use_reusable = simpler_w is not None and hasattr(worker, "_device_buffer")
    chunk_bytes = 64 << 20
    host_bufs = [simpler_w.create_buffer(chunk_bytes) for _ in range(WORLD_SIZE)] if use_reusable else []
    upload = LOG.transfer("KVCACHE", total_kv_8cards, LOG.text("扩展并上传", "Expanding and uploading"), start_time=t0)

    def _begin_pool(index: int, name: str) -> _Transfer:
        raw = int(layouts[name]["bytes"])
        expanded = pool_bytes_per_card[name] * WORLD_SIZE
        LOG.detail("KVCACHE", LOG.text(
            f"[{index}/6] {name}  ·  解压校验 {fmt_bytes(raw)}，扩展到 {fmt_bytes(expanded)}",
            f"[{index}/6] {name}  ·  Verifying {fmt_bytes(raw)}, expanding to {fmt_bytes(expanded)}",
        ))
        return LOG.transfer("KVBLOCKS", raw, f"LZ4 + CRC32  ·  {name}")

    def _copy_slice(
        dst_stacked: Any, rank: int, src_cpu: torch.Tensor, dst_unit_offset: int, unit_bytes: int,
        replicas: list[int] | tuple[int, ...] = (0,),
    ) -> None:
        shard = dst_stacked.shards[rank]
        w = dst_stacked.worker_ids[rank]
        base, view_off = _shard_base_and_offset(shard)
        c = src_cpu.contiguous()
        total = c.numel() * c.element_size()
        dst_off_base = view_off + dst_unit_offset * unit_bytes
        if not use_reusable:
            for req in replicas:
                worker.copy_to(base, c.data_ptr(), total, dst_offset=dst_off_base + req * total, worker_id=w)
                upload.advance(total)
            return
        dst_buf = worker._device_buffer(base, w, "copy_to")
        hb = host_bufs[rank]
        # Stage each byte once per source request. Only the destination address changes across replicas.
        for off in range(0, total, chunk_bytes):
            n = min(chunk_bytes, total - off)
            ctypes.memmove(int(hb.base), c.data_ptr() + off, n)
            for req in replicas:
                simpler_w.copy_to(dst_buf, hb, dst_offset=dst_off_base + req * total + off, nbytes=n)
                upload.advance(n)

    pool_records: list[dict[str, Any]] = []
    done_8cards = 0

    def _log_pool_done(step_idx: int, name: str, pt: float) -> None:
        nonlocal done_8cards
        dt = time.perf_counter() - pt
        b_card = pool_bytes_per_card[name]
        b_all = b_card * WORLD_SIZE
        done_8cards += b_all
        pool_records.append({
            "pool": name,
            "bytes_per_card": b_card,
            "bytes_8cards": b_all,
            "crc32_verified": True,
            "elapsed_sec": round(dt, 3),
        })
        LOG.progress(
            "KVCACHE", done_8cards, total_kv_8cards,
            LOG.text(
                f"[{step_idx}/6] {name}（每卡 {fmt_gb(b_card)}，CRC32 通过）",
                f"[{step_idx}/6] {name} ({fmt_gb(b_card)}/card, CRC32 OK)",
            ),
            elapsed_sec=time.perf_counter() - t0, unit_bytes=True,
            extra=LOG.text("本阶段 ", "Stage ") + fmt_duration(dt),
        )

    try:
        with ThreadPoolExecutor(max_workers=WORLD_SIZE) as pool:
            # 1) window_cache_pool
            pt = time.perf_counter()
            src_cols = plan.src_window_table.shape[-1]
            window_read = _begin_pool(1, "window_cache_pool")

            def _do_window(rank: int) -> None:
                req_map = plan.src_req_indices[rank]
                src_pool = load_rank_shard_to_cpu(
                    pools_dir / "window_cache_pool", layouts["window_cache_pool"], rank, transfer=window_read,
                )
                unit_bytes = int(src_pool[0].numel() * src_pool.element_size())
                for layer in range(N_TARGET_LAYERS):
                    src_base = layer * src_win_per_src
                    dst_base = layer * dst_win_per_src
                    layer_buf = _init_quantized_zeros(torch.empty((dst_win_per_src, *src_pool.shape[1:]), dtype=src_pool.dtype), compressed=False)
                    for req, src_req in enumerate(req_map):
                        for p in range(min(src_cols, plan.req_window_pages)):
                            s_blk = int(plan.src_window_table[rank, src_req, p].item())
                            d_blk = int(plan.target_window_table[rank, req, p].item())
                            if 0 <= s_blk < src_win_per_src:
                                layer_buf[d_blk].copy_(src_pool[src_base + s_blk])
                    _copy_slice(dst_pools["window_cache_pool"], rank, layer_buf, dst_base, unit_bytes)
                del src_pool

            list(pool.map(_do_window, range(WORLD_SIZE)))
            _log_pool_done(1, "window_cache_pool", pt)

            # 2..4) compressed_cache_pool, index_cache_pool, index_cache_scale_pool
            requests_by_source: list[dict[int, list[int]]] = []
            for req_map in plan.src_req_indices:
                groups: dict[int, list[int]] = {}
                for req, src_req in enumerate(req_map):
                    groups.setdefault(src_req, []).append(req)
                requests_by_source.append(groups)
            for step_idx, pool_name in enumerate(("compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool"), 2):
                pt = time.perf_counter()
                compressed_read = _begin_pool(step_idx, pool_name)

                def _do_compressed(rank: int, _pname: str = pool_name) -> None:
                    src_pool = load_rank_shard_to_cpu(
                        pools_dir / _pname, layouts[_pname], rank, transfer=compressed_read,
                    )
                    unit_shape = tuple(src_pool.shape[1:])
                    unit_dtype = src_pool.dtype
                    unit_bytes = int(src_pool[0].numel() * src_pool.element_size())

                    def _alloc_zero(units: int) -> torch.Tensor:
                        buf = torch.empty((units, *unit_shape), dtype=unit_dtype)
                        if _pname == "compressed_cache_pool":
                            return _init_quantized_zeros(buf, compressed=True)
                        buf.view(torch.uint8).zero_()
                        if _pname == "index_cache_scale_pool":
                            buf.view(torch.uint8).fill_(127)
                        return buf

                    def _copy_source(
                        src_base: int, dst_base: int, src_pages: int, req_pages: int, table: torch.Tensor, units: int,
                    ) -> None:
                        source = src_pool.narrow(0, src_base, src_pages * units)
                        pad = _alloc_zero(units)
                        for src_req, targets in requests_by_source[rank].items():
                            packed = _pack_kv_pages(source, table[rank, src_req], req_pages, pad)
                            _copy_slice(dst_pools[_pname], rank, packed, dst_base, unit_bytes, targets)
                        sentinel = dst_base + plan.target_batch * req_pages * units
                        _copy_slice(dst_pools[_pname], rank, pad, sentinel, unit_bytes)

                    for s_idx in range(N_C2A_SOURCES):
                        _copy_source(
                            s_idx * src_c2a_per_src, s_idx * dst_c2a_per_src, src_c2a_per_src,
                            plan.req_c2a_pages, plan.src_c2a_table, 1,
                        )
                    _copy_source(
                        N_C2A_SOURCES * src_c2a_per_src, N_C2A_SOURCES * dst_c2a_per_src, src_c1a_per_src,
                        plan.req_c1a_pages, plan.src_c1a_table, 2,
                    )

                list(pool.map(_do_compressed, range(WORLD_SIZE)))
                _log_pool_done(step_idx, pool_name, pt)

            # 5) state_cache_pool
            pt = time.perf_counter()
            state_read = _begin_pool(5, "state_cache_pool")

            def _do_state(rank: int) -> None:
                req_map = plan.src_req_indices[rank]
                src_pool = load_rank_shard_to_cpu(
                    pools_dir / "state_cache_pool", layouts["state_cache_pool"], rank, transfer=state_read,
                )
                unit_bytes = int(src_pool[0].numel() * src_pool.element_size())
                dst_state_buf = torch.zeros((N_C2A_SOURCES * dst_state_per_src, *src_pool.shape[1:]), dtype=src_pool.dtype)
                for s_idx in range(N_C2A_SOURCES):
                    src_base = s_idx * src_state_per_src
                    dst_base = s_idx * dst_state_per_src
                    for req, src_req in enumerate(req_map):
                        s_slot = int(plan.src_state_block_table[rank, src_req, 0].item())
                        if 0 <= s_slot < src_state_per_src:
                            dst_state_buf[dst_base + req].copy_(src_pool[src_base + s_slot])
                _copy_slice(dst_pools["state_cache_pool"], rank, dst_state_buf, 0, unit_bytes)
                del src_pool, dst_state_buf

            list(pool.map(_do_state, range(WORLD_SIZE)))
            _log_pool_done(5, "state_cache_pool", pt)

            # 6) draft_window_cache
            pt = time.perf_counter()
            src_draft_cols = plan.src_draft_table.shape[-1]
            draft_read = _begin_pool(6, "draft_window_cache")

            def _do_draft(rank: int) -> None:
                req_map = plan.src_req_indices[rank]
                src_pool = load_rank_shard_to_cpu(
                    pools_dir / "draft_window_cache", layouts["draft_window_cache"], rank, transfer=draft_read,
                )
                unit_bytes = int(src_pool[0, 0].numel() * src_pool.element_size())
                dst_draft_buf = _init_quantized_zeros(torch.empty((N_DRAFT_LAYERS, dst_draft_blocks, *src_pool.shape[2:]), dtype=src_pool.dtype), compressed=False)
                for dl in range(N_DRAFT_LAYERS):
                    for req, src_req in enumerate(req_map):
                        for p in range(min(src_draft_cols, plan.req_draft_pages)):
                            s_blk = int(plan.src_draft_table[rank, dl, src_req, p].item())
                            d_blk = int(plan.draft_table[rank, dl, req, p].item())
                            if 0 <= s_blk < src_draft_blocks:
                                dst_draft_buf[dl, d_blk].copy_(src_pool[dl, s_blk])
                _copy_slice(dst_pools["draft_window_cache"], rank, dst_draft_buf, 0, unit_bytes)
                del src_pool, dst_draft_buf

            list(pool.map(_do_draft, range(WORLD_SIZE)))
            _log_pool_done(6, "draft_window_cache", pt)
    finally:
        for hb in reversed(host_bufs):
            simpler_w.release_buffer(hb)

    elapsed = time.perf_counter() - t0
    telemetry = {
        "mode": "real_snapshot_expanded",
        "snapshot_dir": str(Path(snapshot_dir).resolve()),
        "source_requests_per_rank": plan.source_active_per_rank,
        "target_requests_per_rank": plan.target_batch,
        "target_global_batch": plan.target_batch * WORLD_SIZE,
        "source_anchor_tokens": plan.source_max_anchor,
        "max_seq_len": plan.max_seq_len,
        "zero_aliasing_verified": True,
        "crc32_verified": True,
        "bytes_per_card": total_kv_per_card,
        "total_bytes_8cards": total_kv_8cards,
        "elapsed_sec": round(elapsed, 3),
        "agg_gib_per_s": round((total_kv_8cards / (1024.0 ** 3)) / max(elapsed, 1e-6), 2),
        "pools": pool_records,
    }
    LOG.info(
        "KVCACHE",
        LOG.text(
            f"KV 扩展完成，6 个缓存池均通过 CRC32 校验。每卡 {fmt_gb(total_kv_per_card)}，"
            f"合计 {fmt_gb(total_kv_8cards)}，用时 {fmt_duration(elapsed)}，"
            f"总带宽 {telemetry['agg_gib_per_s']:.2f} GiB/s。",
            f"KV-cache expansion complete: {fmt_gb(total_kv_per_card)}/card ({fmt_gb(total_kv_8cards)} total) "
            f"in {fmt_duration(elapsed)} ({telemetry['agg_gib_per_s']:.2f} GiB/s agg, all 6 pools CRC32 OK)",
        ),
    )
    return telemetry
