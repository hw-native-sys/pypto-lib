# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Stream a whole CLI process tree to the terminal and one durable UTF-8 transcript."""

from __future__ import annotations

import argparse
import codecs
from datetime import datetime
import json
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import time
from typing import TextIO

_CSI = re.compile(r"\033\[[0-?]*[ -/]*[@-~]")


def workdir_default() -> Path:
    if os.environ.get("EVAL_WORKDIR"):
        return Path(os.environ["EVAL_WORKDIR"])
    user = os.environ.get("USER")
    if user:
        disk = Path("/data/disk2/users") / user / "v41-dspark-eval"
        if disk.is_dir():
            return disk
    return Path(__file__).resolve().parents[2] / ".v41_dspark_eval_work"


def _mirror(stream, terminal: TextIO, transcript: TextIO, *, heartbeat: str | None = None) -> None:
    """Keep redraws on screen and retain each completed frame once in the log."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    while True:
        # Synchronous model loads can be silent for minutes. Report elapsed
        # time, without guessing a percentage or injecting work into the runner.
        if heartbeat and not pending:
            last = time.monotonic()
            while not select.select([stream], [], [], 15.0)[0]:
                message = f"{datetime.now():%H:%M:%S}  {heartbeat}  +{int(time.monotonic() - last)}s"
                print(message, file=terminal, flush=True)
                print(message, file=transcript)
        block = stream.read1(65536)
        part = decoder.decode(block, final=not block)
        terminal.write(part)
        terminal.flush()
        # Treat carriage returns as separators without duplicating CRLF.
        pending += part
        # CRLF may span two reads. Hold a trailing CR until the next byte.
        held = "\r" if block and pending.endswith("\r") else ""
        lines = re.split(r"(\r\n|\r|\n)", pending.removesuffix(held))
        pending = lines.pop() + held
        for line, sep in zip(lines[::2], lines[1::2]):
            line = _CSI.sub("", line)
            if line or sep.endswith("\n"):
                transcript.write(line + "\n")
        if not block:
            if pending:
                transcript.write(_CSI.sub("", pending) + "\n")
            return


def launch(script: Path, argv: list[str]) -> int:
    """Run outside PyTorch so native workers never fork a process with a log-draining thread."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for flag in ("config", "workdir", "output-dir", "log-dir", "log-file", "lang"):
        parser.add_argument("--" + flag)
    opts, rest = parser.parse_known_args(argv)
    cfg = {}
    if opts.config:
        try:
            raw = json.loads(Path(opts.config).read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg = raw
        except (OSError, ValueError):
            pass  # The child records the full configuration error.
    lang = opts.lang or cfg.get("lang", "zh")
    zh = lang != "en"
    paths = cfg.get("paths", {})
    if not isinstance(paths, dict):
        paths = {}
    wd = Path(opts.workdir or paths.get("workdir") or workdir_default())
    log_dir = Path(opts.log_dir or paths.get("log_dir") or (Path(opts.output_dir or wd) / "logs"))
    command = next((v for v in rest if v in (
        "doctor", "init-config", "sync", "prepare", "dump", "accuracy", "perf", "report", "run",
    )), "eval")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = Path(opts.log_file or log_dir / f"v41_{command}_{stamp}.log").resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ, "V41_EVAL_LOG_FILE": str(path), "V41_EVAL_LANG": str(lang),
        "V41_EVAL_TTY": str(int(sys.stdout.isatty() and os.environ.get("TERM") != "dumb")),
        "COLUMNS": str(shutil.get_terminal_size().columns), "V41_EVAL_T0": str(time.perf_counter()),
        "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
    }
    # Set this before the version check imports pypto.runtime. The perf
    # worker opts back into device strace within its dedicated capture.
    env.setdefault("PYPTO_RUNTIME_LOG", "warning")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        print(("日志文件已存在，请指定新文件 " if zh else "Choose a new log file. Already exists ") + str(path),
              file=sys.stderr)
        return 2
    with os.fdopen(fd, "w", encoding="utf-8", buffering=1) as log:
        def say(line: str) -> None:
            print(line, flush=True)
            print(line, file=log)

        say(("记录本次运行  " if zh else "Recording this run  ") + str(path))
        with subprocess.Popen(
            [sys.executable, str(script), *argv], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
        ) as proc:
            try:
                heartbeat = "[进度]  当前阶段仍在运行，距上次输出" if zh else "[PROGRESS]  Working, time since last output"
                _mirror(proc.stdout, sys.stdout, log, heartbeat=heartbeat)
                code = proc.wait()
            except KeyboardInterrupt:
                if proc.poll() is None:
                    proc.terminate()
                code = 130
        if code:
            say((f"运行中断或失败，退出码 {code}" if zh else f"Run stopped with exit code {code}"))
        say(("终端日志已保存  " if zh else "Terminal log saved  ") + str(path))
        return code if code >= 0 else 128 - code


def test_transcript() -> None:
    from io import BytesIO, StringIO
    from unittest.mock import patch

    class SplitStream(BytesIO):
        def read1(self, n):
            return super().read1(1)

    raw = "启动\r\n\r\033[2K25%\r\033[2K100%\nlast line"
    terminal, log = StringIO(), StringIO()
    _mirror(SplitStream(raw.encode()), terminal, log)
    assert terminal.getvalue() == raw
    assert log.getvalue() == "启动\n25%\n100%\nlast line\n"
    with patch.object(select, "select", side_effect=[([], [], []), ([1], [], []), ([1], [], [])]):
        out, record = StringIO(), StringIO()
        _mirror(BytesIO(b"done\n"), out, record, heartbeat="waiting")
        assert out.getvalue() == record.getvalue() and "waiting" in record.getvalue()
