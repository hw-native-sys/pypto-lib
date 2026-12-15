# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run selected device entries concurrently, borrowing cards at the dispatch boundary."""

import ast
import fcntl
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from pathlib import Path


A5_CARDS = 4


def _try_lock(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


@contextmanager
def slot(directory):
    paths = list(directory.iterdir())
    while True:
        for path in paths:
            with path.open("rb") as lease:
                if _try_lock(lease):
                    yield lease
                    return
        time.sleep(0.1)


@contextmanager
def _locked(path, mode="a"):
    with path.open(mode) as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield file


def _reserved_cards(directory):
    total = 0
    for path in directory.glob("*.lease"):
        with path.open() as lease:
            if _try_lock(lease):
                raise RuntimeError(f"Unconfirmed device task: {path.stem}")
            total += int(lease.read())
    return total


@contextmanager
def card_slots(directory, count, request):
    """A reservation outlives its client until the queue confirms completion."""
    if count not in (1, 2):
        raise ValueError(f"Invalid card count: {count}")
    if not directory.is_dir():
        yield
        return

    gate = directory / "lock"
    path = directory / f"{Path(request).name}.lease"
    # Hold the gate only while updating the budget. Keep the lease locked through submission.
    with ExitStack() as active:
        while True:
            with _locked(gate):
                total = _reserved_cards(directory) + count
                if total <= A5_CARDS:
                    lease = active.enter_context(_locked(path, "x"))
                    lease.write(str(count))
                    lease.flush()
                    break
            time.sleep(0.1)

        print(f"[device] inflight-cards={total} budget={A5_CARDS}", flush=True)
        complete = False
        try:
            yield
            complete = True
        finally:
            # A detached task can still hold cards after the client exits.
            if complete or not subprocess.check_output(["task-submit", "--find", str(request)]).strip():
                with _locked(gate):
                    path.unlink()


def device_count(file, source):
    """Read the mandatory device count from the entry header."""
    header = True
    count = None
    for line in source.splitlines():
        if line.strip() and not line.startswith("#"):
            header = False
        if re.match(r"^\s*#\s*(?:devices\b|ci:\s*(?:devices|no-device|direct-device)\b)", line):
            if not header or count or line not in ("# devices: 1", "# devices: 2"):
                raise ValueError(f"{file}: invalid or duplicate device header: {line}")
            count = int(line[-1])
    if count is None:
        raise ValueError(f"{file}: missing '# devices: 1' or '# devices: 2' header")
    return count


def run_case(file, platform, log, slots):
    source = Path(file).read_text()
    devices = device_count(file, source)
    uses_harness = any(
        isinstance(node, ast.ImportFrom) and node.module in ("golden", "golden.runner")
        and any(name.name == "run" for name in node.names)
        for node in ast.walk(ast.parse(source, filename=file))
    )
    args = [file, "-p", platform]
    env = os.environ.copy()
    build_root = Path(env.get("PYPTO_PROG_BUILD_DIR") or "build_output").resolve()
    build_root.mkdir(parents=True, exist_ok=True)
    env["PYPTO_PROG_BUILD_DIR"] = tempfile.mkdtemp(prefix=f"{Path(file).stem}-", dir=build_root)
    with ExitStack() as admission, log.open("wb") as stream:
        if uses_harness and not re.search(r"^#\s*ci:\s*direct-device\b", source, re.MULTILINE):
            env["PYPTO_CI_DEVICE_COUNT"] = str(devices)
            env["PYPTO_CI_PREPARE_SLOTS"] = str(slots)
            logical_devices = ",".join(str(rank) for rank in range(devices))
            cmd = [sys.executable, "-u", *args, "-d", logical_devices]
        else:
            admission.enter_context(slot(slots / "inflight"))
            admission.enter_context(card_slots(slots / "cards", devices, env["PYPTO_PROG_BUILD_DIR"]))
            cmd = ["bash", ".github/scripts/run_device_tests.sh", "--submit", str(devices), *args]
        # Bound the whole entry, including host preparation and time in the device queue.
        return subprocess.run(
            ["timeout", "-k", "10s", "4500s", *cmd], env=env, stdout=stream, stderr=subprocess.STDOUT,
        ).returncode


def write_results(results):
    target = Path("results.tsv")
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(f"{file}\t{status}\n" for file, status in results.items()))
    tmp.replace(target)


def print_case_log(path, metrics):
    """Print the transcript and collect dispatch metrics in the same pass."""
    if not path.is_file():
        return
    started = False
    blank_lines = 0
    with path.open("rb") as stream:
        for line in stream:
            if line.startswith((b"[device] inflight-cards=", b"[device] queue-seconds=")):
                metrics.append(line.removeprefix(b"[device] ").rstrip())
            if not line.strip():
                blank_lines += 1
                continue
            if started and blank_lines:
                sys.stdout.buffer.write(b"\n" * blank_lines)
            sys.stdout.buffer.write(line.rstrip(b"\r\n") + b"\n")
            started = True
            blank_lines = 0


def write_summary(platform, metrics):
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    peak, queue, replay = 0, [], 0.0
    for line in metrics:
        if match := re.fullmatch(rb"inflight-cards=(\d+) budget=\d+", line):
            peak = max(peak, int(match[1]))
        elif match := re.fullmatch(rb"queue-seconds=(\d+\.?\d*) replay-card-seconds=(\d+\.?\d*)", line):
            queue.append(float(match[1]))
            replay += float(match[2])
    with Path(summary).open("a") as stream:
        print(f"### {platform} device dispatch\n", file=stream)
        if peak:
            print(f"- Peak reserved cards: {peak}", file=stream)
        if queue:
            p95 = sorted(queue)[math.ceil(len(queue) * 0.95) - 1]
            print(f"- Submit-to-replay p95: {p95:.2f} s ({len(queue)} completed intervals)", file=stream)
            print(f"- Replay card-seconds: {replay:.2f}", file=stream)
        else:
            print("- No complete replay timing samples", file=stream)


def main():
    platform = os.environ["PLATFORM"]
    if platform not in ("a2a3", "a5"):
        raise ValueError(f"unsupported device platform: {platform}")
    results = dict.fromkeys(os.environ["FILES"].split(), "missing")
    write_results(results)
    compile_workers = int(os.environ.get("PYPTO_CI_COMPILE_WORKERS", "8"))
    golden_workers = int(os.environ.get("PYPTO_CI_DEVICE_WORKERS", "2"))
    if compile_workers < 1 or golden_workers < 1:
        raise ValueError("PYPTO_CI_COMPILE_WORKERS and PYPTO_CI_DEVICE_WORKERS must be positive")
    inflight = 2 * golden_workers
    card_budget = A5_CARDS if platform == "a5" else None
    total = len(results)
    width = len(str(total))
    print(
        f"[device][{platform}] cases={total} compile={compile_workers} "
        f"golden={golden_workers} in-flight={inflight}", flush=True,
    )
    if card_budget:
        print(f"[device][{platform}] card-budget={card_budget}", flush=True)
    with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=compile_workers + inflight) as pool:
        slots = Path(temp)
        for name, limit in (("compile", compile_workers), ("golden", golden_workers), ("inflight", inflight)):
            (slots / name).mkdir()
            for index in range(limit):
                (slots / name / str(index)).touch()
        if card_budget:
            (slots / "cards").mkdir()
        metrics = []
        tasks = {}
        for index, file in enumerate(results):
            log = Path(temp) / f"{index}.log"
            tasks[pool.submit(run_case, file, platform, log, slots)] = (file, log)
        for done, future in enumerate(as_completed(tasks), 1):
            file, log = tasks[future]
            detail = None
            try:
                rc = future.result()
            except Exception as error:
                detail = f"{type(error).__name__}: {error}"
                rc = 1
            results[file] = "pass" if rc == 0 else "fail"
            write_results(results)
            print(f"::group::[{done:>{width}}/{total}] {results[file].upper()} {file}", flush=True)
            print_case_log(log, metrics)
            if detail:
                print(detail)
            if rc:
                print(f"::error file={file}::FAIL (exit {rc})")
            print("::endgroup::", flush=True)
        write_summary(platform, metrics)
    return int("fail" in results.values())


if __name__ == "__main__":
    sys.exit(main())
