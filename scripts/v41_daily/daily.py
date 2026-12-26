# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the two prepared A5 workloads and refresh their existing comments independently."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback

from publish import publish, target
from reports import BEIJING, SUITES, check_inputs, read, require


def log(*args):
    print(datetime.now(BEIJING).isoformat(timespec="seconds"), *args, flush=True)


def run(argv, output, timeout):
    with output.open("a") as stream:
        subprocess.run(argv, check=True, timeout=timeout, stdout=stream, stderr=subprocess.STDOUT)


def deployment(state, mode):
    return state / "tracking" if mode == "latest" else state


def sync(state, work, mode, check_only):
    """Resolve the three main branches exactly once under the daily lock."""
    root = deployment(state, mode)
    (work / "version-mode").write_text(mode + "\n")
    if mode == "latest":
        if not check_only:
            run(["bash", root / "sync.sh"], work / "sync.log", 5400)
        shutil.copyfile(root / "latest.json", work / "latest.json")
        log("Selected components", read(work / "latest.json").strip())


def preflight(state, suite, work, mode="fixed", *, prepare=False):
    home = deployment(state, mode) / suite
    target(state, suite)
    require(shutil.disk_usage(work).free > 2 << 30, "Less than 2 GiB for logs and reports")
    if mode == "latest" and prepare:
        run(["bash", home / "prepare.sh"], work / f"{suite}-prepare.log", 7200)
    # Never allocate hardware for a site deployment that still points at the retired inputs.
    check_inputs(suite, json.loads(read(home / "versions.json")))
    command = ["bash", home / "preflight.sh"]
    if suite == "throughput":
        command += ["perf", "8,16,32,64,128,256"]
    run(command, work / f"{suite}-preflight.log", 600)


@contextmanager
def warmed(state, suite, work, deadline, mode="fixed"):
    paths = deployment(state, mode) / "inputs.json"
    inputs = json.loads(read(paths if paths.exists() else state / "inputs.json"))
    ready = work / f"{suite}.ready"
    site = deployment(state, mode) / suite / "warm.sh"
    warmer = ["bash", site] if site.is_file() else [sys.executable, "-u", Path(__file__).with_name("warm.py")]
    argv = [*warmer, suite, "--ready", ready,
            "--timeout", str(max(1, deadline - time.monotonic())), "--checkpoint", inputs["checkpoint"],
            "--weights", inputs[suite]]
    with (work / f"{suite}-warm.log").open("a") as stream:
        process = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT)
        try:
            def wait_for_heat():
                while process.poll() is None and time.monotonic() < deadline:
                    try:
                        if time.time() - ready.stat().st_mtime < 180:
                            return
                    except FileNotFoundError:
                        pass
                    time.sleep(5)
                raise RuntimeError(f"Could not warm {suite} within the scheduling window")

            wait_for_heat()
            yield ready, process.pid, wait_for_heat
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            ready.unlink(missing_ok=True)


def submit(board, work, label, gate, deadline):
    """Only the device step belongs in the allocator. Gate again when the job really starts."""
    ready, pid, wait = gate
    marker = shlex.quote(str(ready))
    # A complete page scan may temporarily withdraw the marker just as the
    # previous owner releases all eight cards. Wait briefly within the same
    # 179-second budget, then decline the allocation if still cold.
    command = (
        f'left=35; while kill -0 {pid} 2>/dev/null && test "$left" -gt 0; do '
        f'if test -s {marker} && test "$(find {marker} -mmin -3 -print 2>/dev/null)" = {marker}; '
        'then break; fi; left=$((left-1)); sleep 1; done; '
        f'if test "$left" -eq 0 || ! kill -0 {pid} 2>/dev/null; '
        'then echo "daily: cold inputs before launch"; exit 74; fi; '
        + shlex.join(list(map(str, board))) + ' "$TASK_DEVICE"'
    )
    while True:
        wait()
        queue = int(deadline - time.monotonic()) - 210
        require(queue > 0, "Insufficient time for another allocation")
        result = subprocess.run(["task-submit", "--device", "auto", "--device-num", "8",
                                 "--timeout", str(queue), "--max-time", "179", command],
                                capture_output=True, text=True, timeout=45)
        if result.returncode != 75:
            break
        time.sleep(40)
    result.check_returncode()
    identifier = result.stdout.strip()
    require(re.fullmatch("task_[0-9_]+", identifier), "Unexpected task ID")
    log(label, identifier)
    with (work / f"{label}.id").open("a") as record:
        print(identifier, file=record)
    output = work / f"{label}.log"
    try:
        run(["task-submit", "--timeout", str(queue), "--wait", identifier], output, queue + 240)
    except subprocess.CalledProcessError:
        if "daily: cold inputs before launch" in read(output).splitlines():
            output.rename(work / f"{label}-{identifier}.cold.log")
            return False
        raise
    except BaseException:
        # Do not leave an unobserved pending allocation after a local timeout.
        status = subprocess.run(["task-submit", "--status", identifier], capture_output=True, text=True, timeout=20)
        if status.stdout.strip() == "pending":
            subprocess.run(["task-submit", "--cancel", identifier], check=False, timeout=20)
        raise
    return True


def stages(home, suite, source, mode):
    """Plan immutable, separately named measurements under a common component lock."""
    launcher = ["bash", home / "board.sh"]
    if suite == "lowlat":
        yield suite, [*launcher, "perf", source]
        return
    if mode == "latest":
        yield "accuracy", [*launcher, "accuracy", source / "accuracy"]
    for group in (("host", "device") if mode == "latest" else ("perf",)):
        for batches in ("8,16", "32,64", "128,256"):
            label = group + "_" + batches.replace(",", "_")
            path = source if group == "perf" else source / group
            yield label, [*launcher, group, path, batches]


def retire_cold_attempt(work, board):
    """Archive only the interrupted stage. Never resume a pair from a failed launch."""
    if len(board) == 4 and board[2] == "accuracy":
        folder = board[3]
        require(folder == work / "throughput" / "accuracy", "Unexpected EP8 retry")
        if folder.exists():
            folder.rename(Path(tempfile.mkdtemp(dir=work, prefix="cold-ep8-")) / "accuracy")
        return
    if len(board) != 5 or board[2] not in ("host", "device"):
        return
    _, _, group, folder, pair = board
    require(folder == work / "throughput" / group and pair in ("8,16", "32,64", "128,256"),
            "Unexpected throughput retry")
    paths = [folder / f"display-{pair.replace(',', '_')}.log"]
    for batch in pair.split(","):
        paths.append(folder / "ep64" / f"gb{8 * int(batch)}.json")
        paths.extend(p.parent for p in (folder / "tasks").glob(f"traces-*/b{batch}.strace.log"))
    if any(p.exists() for p in paths):
        target = Path(tempfile.mkdtemp(dir=work, prefix=f"cold-{group}-"))
        for item in paths:
            if item.exists():
                item.rename(target / item.name)


def measure(state, suite, work, budget, mode):
    home, source = deployment(state, mode) / suite, work / suite
    preflight(state, suite, work, mode, prepare=True)
    deadline = time.monotonic() + budget
    with warmed(state, suite, work, deadline, mode) as gate:
        for label, board in stages(home, suite, source, mode):
            while not submit(board, work, label, gate, deadline):
                retire_cold_attempt(work, board)
                log("Inputs cooled in queue, waiting for another complete scan", label)
                time.sleep(15)
    if suite == "throughput":
        for group in (("host", "device") if mode == "latest" else ("",)):
            run(["bash", home / "report.sh", source / group], work / f"report{group}.log", 300)
    with (state / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish(state, suite, source, operation="refresh")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--version-mode", choices=("latest", "fixed"))
    parser.add_argument("--check-only", action="store_true", help="Offline preflight and GitHub read checks only")
    parser.add_argument("--budget", type=int, default=21600, help="Seconds per suite, including queue time")
    args = parser.parse_args()
    state = args.state.resolve()
    os.umask(0o077)
    require(not os.environ.get("PYTHONOPTIMIZE"), "The local trace checkers require assertions")
    require(shutil.which("gh") and shutil.which("git") and shutil.which("task-submit"), "Missing site tools")
    with (state / "daily.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("Daily run already active")
            return 0
        day = datetime.now(BEIJING).date().isoformat()
        work = state / "run" / ("preflight" if args.check_only else day)
        if work.exists() and not args.check_only:
            log("Already attempted today", day)
            return 0
        work.mkdir(parents=True, exist_ok=args.check_only)
        selection = state / "version-mode"
        mode = args.version_mode or (read(selection).strip() if selection.is_file() else "latest")
        require(mode in ("fixed", "latest"), "Invalid daily component mode")
        log("Version mode", mode)
        try:
            sync(state, work, mode, args.check_only)
        except Exception:
            traceback.print_exc()
            (work / "status.json").write_text(json.dumps(dict.fromkeys(SUITES, "failed: sync")) + "\n")
            return 1
        outcomes = {}
        for suite in SUITES:
            log("Starting", suite)
            try:
                if args.check_only:
                    preflight(state, suite, work, mode)
                else:
                    measure(state, suite, work, args.budget, mode)
                outcomes[suite] = "checked" if args.check_only else "updated"
            except Exception as exc:
                traceback.print_exc()
                outcomes[suite] = f"failed: {type(exc).__name__}"
            log(suite, outcomes[suite])
            (work / "status.json").write_text(json.dumps(outcomes) + "\n")
        return int(any(v.startswith("failed") for v in outcomes.values()))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    raise SystemExit(main())
