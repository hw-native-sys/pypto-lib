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


@contextmanager
def slot(directory):
    paths = list(directory.iterdir())
    while True:
        for path in paths:
            with path.open("rb") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield lease
                return
        time.sleep(0.1)


@contextmanager
def card_slots(directory, count):
    if not directory.is_dir():
        yield ()
        return

    paths = sorted(directory.glob("card-*"))
    if not 0 < count <= len(paths):
        raise ValueError(f"requested {count} cards with a budget of {len(paths)}")

    # Serialize admission so requests reserve every required token atomically.
    with (directory / "lock").open("rb") as gate, ExitStack() as held:
        while True:
            fcntl.flock(gate, fcntl.LOCK_EX)
            available = []
            with ExitStack() as probe:
                for path in paths:
                    lease = probe.enter_context(path.open("rb"))
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    available.append(lease)
                if len(available) >= count:
                    for lease in available[count:]:
                        lease.close()
                    held.enter_context(probe.pop_all())
                    print(f"[device] inflight-cards={len(paths) - len(available) + count} "
                          f"budget={len(paths)}", flush=True)
                    break
            fcntl.flock(gate, fcntl.LOCK_UN)
            time.sleep(0.1)
        fcntl.flock(gate, fcntl.LOCK_UN)
        try:
            yield tuple(lease.fileno() for lease in available[:count])
        finally:
            fcntl.flock(gate, fcntl.LOCK_EX)


def device_count(file, source):
    count = re.search(r"^#[ \t]*ci:[ \t]*devices=([^\r\n]*)", source, re.MULTILINE)
    declared = count[1].strip() if count else "1"
    if declared not in ("1", "2"):
        raise ValueError(f"{file}: CI device count must be 1 or 2")
    return int(declared)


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
        leases = ()
        if uses_harness and not re.search(r"^#\s*ci:\s*direct-device\b", source, re.MULTILINE):
            env["PYPTO_CI_DEVICE_COUNT"] = str(devices)
            env["PYPTO_CI_PREPARE_SLOTS"] = str(slots)
            logical_devices = ",".join(str(rank) for rank in range(devices))
            cmd = [sys.executable, "-u", *args, "-d", logical_devices]
        else:
            admission.enter_context(slot(slots / "inflight"))
            leases = admission.enter_context(card_slots(slots / "cards", devices))
            cmd = ["bash", ".github/scripts/run_device_tests.sh", "--submit", str(devices), *args]
        # Bound the whole entry, including host preparation and time in the device queue.
        return subprocess.run(
            ["timeout", "-k", "10s", "4500s", *cmd], env=env, stdout=stream, stderr=subprocess.STDOUT,
            pass_fds=leases,
        ).returncode


def write_results(results):
    target = Path("results.tsv")
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(f"{file}\t{status}\n" for file, status in results.items()))
    tmp.replace(target)


def print_case_log(path):
    """Keep internal spacing and print each case transcript on whole lines."""
    if not path.is_file():
        return
    started = False
    blank_lines = 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                blank_lines += 1
                continue
            if started and blank_lines:
                sys.stdout.buffer.write(b"\n" * blank_lines)
            sys.stdout.buffer.write(line.rstrip(b"\r\n") + b"\n")
            started = True
            blank_lines = 0


def write_summary(platform, logs):
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    peaks, queue, replay = [], [], []
    for log in logs:
        if not log.is_file():
            continue
        with log.open(errors="replace") as stream:
            for line in stream:
                if match := re.match(r"\[device\] inflight-cards=(\d+) budget=\d+$", line):
                    peaks.append(int(match[1]))
                if match := re.match(
                    r"\[device\] queue-seconds=([\d.]+) replay-card-seconds=([\d.]+)$", line,
                ):
                    queue.append(float(match[1]))
                    replay.append(float(match[2]))
    with Path(summary).open("a") as stream:
        print(f"### {platform} device dispatch\n", file=stream)
        if peaks:
            print(f"- Peak reserved cards: {max(peaks)}", file=stream)
        if queue:
            p95 = sorted(queue)[math.ceil(len(queue) * 0.95) - 1]
            print(f"- Submit-to-replay p95: {p95:.2f} s ({len(queue)} completed intervals)", file=stream)
            print(f"- Replay card-seconds: {sum(replay):.2f}", file=stream)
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
    card_budget = 4 if platform == "a5" else None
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
            cards = slots / "cards"
            cards.mkdir()
            (cards / "lock").touch()
            for index in range(card_budget):
                (cards / f"card-{index}").touch()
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
            print_case_log(log)
            if detail:
                print(detail)
            if rc:
                print(f"::error file={file}::FAIL (exit {rc})")
            print("::endgroup::", flush=True)
        write_summary(platform, (log for _, log in tasks.values()))
    return int("fail" in results.values())


if __name__ == "__main__":
    sys.exit(main())
