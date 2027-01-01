# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Allocate eight A5 cards only for capture and replay. All preparation runs on CPU."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
import re
import shlex
import subprocess
import time

from provision import case_dir

OK = "completed (exit=0)"
QUEUE_SECONDS = 4 * 60 * 60


def command(script, variables, *args):
    exports = " ".join(f"{key}={shlex.quote(str(value))}" for key, value in variables.items())
    return f'test -n "$TASK_DEVICE" && export {exports} && exec {shlex.join(["bash", str(script), *args])}'


def query(option, task):
    # An overloaded host can stall the CLI even while a queued job is alive.
    # Retry read-only observations only. Never resubmit on an unknown state.
    for attempt in range(5):
        try:
            return subprocess.check_output(["task-submit", option, task], text=True, timeout=90).strip()
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            if attempt == 4:
                raise
            time.sleep(10)


def submit(directory, cmd):
    # The submission lock and ID also cover a recovery after the launcher exits.
    with (directory / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        task_file = directory / "task-id"
        if task_file.exists():
            if (directory / "command").read_text().strip() != cmd:
                raise ValueError(f"Another command owns {directory}")
            task = task_file.read_text().strip()
        else:
            (directory / "command").write_text(cmd + "\n")
            for attempt in range(75):
                result = subprocess.run(
                    [
                        "task-submit",
                        "--device",
                        "auto",
                        "--device-num",
                        "8",
                        "--timeout",
                        str(QUEUE_SECONDS),
                        "--max-time",
                        "179",
                        cmd,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                if result.returncode != 75 or attempt == 74:
                    if result.returncode:
                        raise RuntimeError(f"Queue rejected {directory}: {result.stderr or result.stdout}")
                    break
                delay = re.search(r"(\d+) 秒后重试", result.stderr + result.stdout)
                time.sleep(int(delay[1]) + 1 if delay else 35)
            task = result.stdout.strip()
            task_file.write_text(task + "\n")
        if not re.fullmatch(r"task_[0-9_]+", task):
            raise ValueError(f"Invalid task ID for {directory}")
        print(f"{directory.name} {task}", flush=True)
        deadline = time.monotonic() + QUEUE_SECONDS
        while True:
            status = query("--status", task)
            if status.startswith("pending") and time.monotonic() >= deadline:
                # A race with assignment is harmless. If already running, wait for the worker.
                subprocess.run(["task-submit", "--cancel", task], timeout=60)
                status = query("--status", task)
            if not status.startswith(("pending", "running")):
                break
            time.sleep(8)
        (directory / "task-status").write_text(status + "\n")
        with (directory / "task.log").open("w") as log:
            subprocess.run(
                ["task-submit", "--log", task], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90
            )
        if status != OK:
            raise RuntimeError(f"{directory.name} {task} {status}")
        print(f"{directory.name} {status}", flush=True)


def capture(work, n, *, natural=False):
    root = work / "real-di"
    dest = root / f"real-{n}"
    dest.mkdir(exist_ok=True)
    if not (root / "real-moe-ready").exists():
        raise ValueError("Prepare the routed weights before capture")
    if n != 4096 and (root / "real-4096/task-status").read_text().strip() != OK:
        raise ValueError("Capture the 4K weight bank first")
    cmd = command(
        root / "run-host.sh",
        {
            "PREFILL_DI_SOURCE": os.environ["PREFILL_DI_SOURCE"],
            "PREFILL_DI_PYTHON": os.environ["PREFILL_DI_PYTHON"],
            "PREFILL_CANN_ENV": os.environ.get("PREFILL_DI_ENV", ""),
            "DI_RESULT": dest,
            "DI_MODEL_METADATA": root / "checkpoint-engram-div4",
            "DI_PYPTO_PACKED_EXPERTS": (root / "real-moe-dir").read_text().strip(),
            "DI_ACCURACY_ONLY": int(natural),
            "DI_PREFILL_CHUNK": n,
            "DI_NONCACHED": min(n, 4096),
            "DI_NEXTN": 5 if n <= 8192 else 0,
            "DI_EXPORT_DENSE_BANK": int(n == 4096),
            "DI_SHARED_ENGRAM_FIXTURE": int(not natural),
            "MASTER_PORT": 29896,
        },
    )
    submit(dest, cmd)


def replay_env(work):
    return {
        "PREFILL_CANN_ENV": os.environ.get("PREFILL_CANN_ENV", ""),
        "PREFILL_CHECKPOINT": os.environ["PREFILL_CHECKPOINT"],
        "PREFILL_SELECTED_ENV": str(work / "resolved.sh"),
        "PREFILL_PTO_PYTHON": os.environ["PREFILL_PTO_PYTHON"],
        "PYPTO_ROOT": os.environ["PYPTO_ROOT"],
    }


@contextmanager
def staged(case, env):
    """Keep the shared tensors alive until the scheduler finishes the device call."""
    ready = case / "shared/ready"
    release = case / "shared/release"
    if ready.exists() or release.exists():
        raise ValueError(f"Archive the previous replay before reusing {case}")
    with (case / "shared-stage.log").open("w") as log:
        keeper = subprocess.Popen(
            ["bash", "replay.sh", "stage"],
            cwd=case,
            env={**os.environ, **env},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 1800
            while not ready.exists():
                if keeper.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Input staging failed, see {log.name}")
                time.sleep(2)
            if keeper.poll() is not None:
                raise RuntimeError("Shared tensor owner exited before allocation")
            yield
        finally:
            if release.parent.exists():
                release.touch()
            try:
                keeper.wait(timeout=30)
            except subprocess.TimeoutExpired:
                keeper.kill()
                keeper.wait()


def replay(work, n):
    case = case_dir(work, n)
    ref = work / "real-di" / f"real-{n}"
    if not (case / "binaries-ready").exists() or (ref / "task-status").read_text().strip() != OK:
        raise ValueError(f"Missing compiled program or DeepInfer capture for {n}")
    for rank in range(8):
        for stem in ("kv", "input-", "sampler-", "engram-rank"):
            if not (ref / f"{stem}{rank}.pt").stat().st_size:
                raise ValueError(f"Incomplete capture for {n} rank {rank}")
    env = replay_env(work)
    if os.getenv("PREFILL_CHIP_SWIMLANE") == "1" and not (case / "accuracy-only").is_file():
        env["PREFILL_CHIP_SWIMLANE"] = "1"
    with staged(case, env):
        submit(case, command(case / "replay.sh", env, "run"))
    if "[FWD] Aligned output sanity checks passed." not in (case / "task.log").read_text():
        raise RuntimeError(f"Missing replay checks for {n}")
