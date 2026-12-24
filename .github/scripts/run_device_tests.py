# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run a device sweep with one four-card allocation and independent host preparation."""

import argparse
import ast
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from threading import Condition
from time import monotonic, sleep

from detect_changes import imports_run_operator

SWEEP_CARDS = 4
SWEEP_TARGET = 600
WORKER_LIMIT = 600
CLEANUP_SECONDS = 30  # Includes the 10s kill grace and status publication.


def _pin_inputs(directory, live):
    # The entry may time out while task-submit is queued. Retain the same
    # sealed memfds through the sweep process without copying their data.
    for path in (directory / "request.pt", *directory.glob("window-*")):
        source = live.enter_context(path.open("rb"))
        path.unlink()
        path.symlink_to(f"/proc/{os.getpid()}/fd/{source.fileno()}")


class DeviceSweep:
    """Start one queue task on first use and keep prepared inputs bounded."""

    def __init__(self, root):
        self.root = root
        self.condition = Condition()
        self.free = SWEEP_CARDS
        self.task = None

    def check_queue(self):
        if self.task is not None and self.task.poll() is not None:
            raise RuntimeError(f"task-submit already exited with status {self.task.returncode}")

    @contextmanager
    def reserve(self, count):
        with self.condition:
            while self.free < count:
                self.check_queue()
                self.condition.wait(timeout=0.2)
            self.check_queue()
            self.free -= count
        try:
            with tempfile.TemporaryDirectory(prefix="ci-dispatch-", dir=self.root) as temp:
                yield Path(temp)
        finally:
            with self.condition:
                self.free += count
                self.condition.notify_all()

    def dispatch(self, directory, count, build_dir, log, case, entry=None):
        # Publish only fully staged requests. The allocator runs in the same checkout.
        request = directory / "request.json"
        request.write_text(json.dumps({"count": count, "build": build_dir, "case": case, "entry": entry}))
        request.rename(directory / "ready")
        with self.condition:
            if self.task is None:
                print(f"[device] submitting sweep: cards={SWEEP_CARDS}", flush=True)
                self.task = subprocess.Popen([
                    "bash", ".github/scripts/run_device_tests.sh", "--submit", str(SWEEP_CARDS),
                    __file__, "--sweep", str(self.root),
                ])

        status = directory / "status"
        while self.task.poll() is None and not status.exists():
            sleep(0.1)
        worker_log = directory / "worker.log"
        if worker_log.exists():
            with worker_log.open("rb") as source:
                shutil.copyfileobj(source, log)
        if not status.exists():
            raise RuntimeError(f"task-submit exit={self.task.returncode} without worker status")
        return int(status.read_text())

    def finish(self):
        if self.task is None:
            return 0
        (self.root / "done").touch()
        return self.task.wait()

    def serve(self, channel, limit, build_dir, log, case):
        request = channel.recv(32)
        if not request:
            return
        count = int(request) if request.isdigit() else 0
        if not 1 <= count <= limit:
            channel.sendall(f"error: invalid dispatch count {count} for entry limit {limit}".encode())
            return
        with self.reserve(count) as directory, ExitStack() as live:
            channel.sendall(os.fsencode(directory))
            if channel.recv(32) != b"ready":
                return
            try:
                _pin_inputs(directory, live)
                code = self.dispatch(directory, count, build_dir, log, case)
                if code:
                    raise RuntimeError(f"device worker exited with status {code}")
            except Exception as error:
                channel.sendall(f"error: {error}".encode()[:4096])
                return
            channel.sendall(b"ok")
            channel.recv(1)  # Keep outputs until Golden has read them or disconnected.


def _publish_status(directory, code):
    status = directory / "status.tmp"
    status.write_text(str(code))
    status.replace(directory / "status")


def execute_sweep(root, devices):
    """Run ready entries on disjoint cards until the host closes this allocation."""
    if len(devices) != SWEEP_CARDS or len(set(devices)) != SWEEP_CARDS or min(devices) < 0:
        raise ValueError(f"expected {SWEEP_CARDS} distinct allocated devices, got {devices}")
    start = monotonic()
    deadline = start + int(os.environ["PYPTO_CI_DEVICE_MAX_TIME"]) - CLEANUP_SECONDS
    active = {}
    card_seconds = defaultdict(float)
    failed = False
    while active or (root.exists() and not (root / "done").exists()):
        for worker, (directory, assigned, case, started) in list(active.items()):
            code = worker.poll()
            if code is None:
                continue
            del active[worker]
            card_seconds[case] += len(assigned) * (monotonic() - started)
            devices.extend(assigned)
            failed |= code != 0
            _publish_status(directory, code)
            print(f"[device] {case} devices={assigned} exit={code}", flush=True)

        seconds = min(WORKER_LIMIT, int(deadline - monotonic()))
        if seconds <= 0:
            if not active:
                print("::error::Device sweep exhausted its execution budget", flush=True)
                failed = True
                break
            sleep(0.1)
            continue
        for ready in root.glob("*/ready"):
            directory = ready.parent
            request = json.loads(ready.read_text())
            count = request["count"]
            # The host reserves capacity before staging each request.
            if not 1 <= count <= len(devices):
                raise ValueError(f"cannot assign {count} of {len(devices)} available devices")
            ready.unlink()
            assigned = devices[:count]
            ids = ",".join(map(str, assigned))
            args = request["entry"] or [".github/scripts/ci_device.py", str(directory)]
            env = dict(os.environ, TASK_DEVICE=ids, PYPTO_PROG_BUILD_DIR=request["build"])
            try:
                with (directory / "worker.log").open("wb") as log:
                    worker = subprocess.Popen(
                        ["timeout", "-k", "10s", f"{seconds}s", sys.executable, "-u", *args, "-d", ids],
                        env=env, stdout=log, stderr=subprocess.STDOUT,
                    )
            except OSError as error:
                print(f"[device] {directory.name} failed to launch: {error}", flush=True)
                failed = True
                _publish_status(directory, 1)
                continue
            del devices[:count]
            active[worker] = directory, assigned, request["case"], monotonic()
        sleep(0.1)
    elapsed = monotonic() - start
    # Apportion allocated time across entries by actual card use, excluding queue wait.
    total = sum(card_seconds.values())
    if total and root.exists():
        timings = {case: elapsed * cost / total for case, cost in card_seconds.items()}
        (root / "timings.json").write_text(json.dumps(timings))
    print(f"[device] four-card sweep finished in {elapsed:.1f}s", flush=True)
    if elapsed > SWEEP_TARGET:
        print("::warning::Device sweep exceeded the 10-minute execution target")
    return int(failed)


def device_count(file, source):
    count = re.search(r"#\s*ci:\s*devices=(\d+)", source)
    devices = int(count[1]) if count else 1
    if devices not in (1, 2):
        raise ValueError(f"invalid device count in {file}")
    return devices


def device_matrix(selections):
    """Balance model sweeps over at most two runners per platform."""
    timings = {}
    with suppress(OSError, ValueError):
        timings = json.loads(Path("device-times.json").read_text())
    jobs = []
    for platform, files in selections:
        history = timings.get(platform) if isinstance(timings, dict) else None
        costs = {}
        for file in dict.fromkeys(files.split()):
            if not file.startswith("models/"):
                costs[file] = 3  # Smoke examples share a runner with small model changes.
                continue
            seconds = history.get(file) if isinstance(history, dict) else None
            if not isinstance(seconds, (int, float)) or not 0 < seconds < float("inf"):
                # Cold start: estimate 20 seconds per requested card for an unseen model.
                seconds = 20 * device_count(file, Path(file).read_text())
            costs[file] = seconds
        if not costs:
            continue
        models = [cost for file, cost in costs.items() if file.startswith("models/")]
        split = len(models) > 1 and sum(models) >= SWEEP_TARGET
        shards = [[], []] if split else [[]]
        loads = [0] * len(shards)
        for file in sorted(costs, key=costs.get, reverse=True):
            index = loads.index(min(loads))
            shards[index].append(file)
            loads[index] += costs[file]
        for index, shard in enumerate(shards, 1):
            print(f"[device][{platform}] shard={index} cases={len(shard)} estimate={loads[index - 1]:.0f}s",
                  file=sys.stderr)
            jobs.append({"platform": platform, "shard": index, "files": " ".join(shard)})
    return jobs


def run_case(file, platform, log, slots, sweep):
    sweep.check_queue()
    source = Path(file).read_text()
    devices = device_count(file, source)
    # Entries that drive the runtime themselves need the allocation for their whole CLI.
    tree = ast.parse(source, filename=file)
    uses_harness = imports_run_operator(tree) or any(
        isinstance(node, ast.ImportFrom) and node.module in ("golden", "golden.runner")
        and any(name.name == "run" for name in node.names)
        for node in ast.walk(tree)
    )
    args = [file, "-p", platform]
    env = os.environ.copy()
    build_root = Path(env.get("PYPTO_PROG_BUILD_DIR") or "build_output").resolve()
    build_root.mkdir(parents=True, exist_ok=True)
    env["PYPTO_PROG_BUILD_DIR"] = tempfile.mkdtemp(prefix=f"{Path(file).stem}-", dir=build_root)
    timeout = ["timeout", "-k", "10s", "4500s"]
    with log.open("wb", buffering=0) as stream:
        if not uses_harness or re.search(r"^#\s*ci:\s*direct-device\b", source, re.MULTILINE):
            with sweep.reserve(devices) as directory:
                return sweep.dispatch(directory, devices, env["PYPTO_PROG_BUILD_DIR"], stream, file, args)

        env["PYPTO_CI_DEVICE_COUNT"] = str(devices)
        env["PYPTO_CI_PREPARE_SLOTS"] = str(slots)
        logical_devices = ",".join(str(rank) for rank in range(devices))
        cmd = [*timeout, sys.executable, "-u", *args, "-d", logical_devices]
        endpoint = str(log.with_suffix(".sock"))
        env["PYPTO_CI_DISPATCH_SOCKET"] = endpoint
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(endpoint)
            listener.listen()
            # Check for entry exit even if it never requests a device.
            listener.settimeout(0.2)
            with subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT) as process:
                while process.poll() is None:
                    # A timed-out entry can disconnect before acknowledging its result.
                    with suppress(TimeoutError, BrokenPipeError, ConnectionResetError):
                        channel, _ = listener.accept()
                        with channel:
                            sweep.serve(channel, devices, env["PYPTO_PROG_BUILD_DIR"], stream, file)
                return process.returncode


def write_results(results, timings=None):
    target = Path("results.tsv")
    tmp = target.with_suffix(".tmp")
    times = timings or {}
    tmp.write_text("".join(f"{file}\t{status}\t{times.get(file, 0):.3f}\n" for file, status in results.items()))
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
    total = len(results)
    width = len(str(total))
    print(
        f"[device][{platform}] cases={total} compile={compile_workers} "
        f"golden={golden_workers} in-flight cards={SWEEP_CARDS}", flush=True,
    )
    scratch = Path.cwd() / "build_output"
    scratch.mkdir(exist_ok=True)
    with (
        tempfile.TemporaryDirectory() as temp,
        tempfile.TemporaryDirectory(prefix="ci-sweep-", dir=scratch) as root,
        ThreadPoolExecutor(max_workers=compile_workers + SWEEP_CARDS) as pool,
    ):
        sweep = DeviceSweep(Path(root))
        slots = Path(temp)
        for name, limit in (("compile", compile_workers), ("golden", golden_workers)):
            (slots / name).mkdir()
            for index in range(limit):
                (slots / name / str(index)).touch()
        tasks = {}
        for index, file in enumerate(results):
            log = Path(temp) / f"{index}.log"
            tasks[pool.submit(run_case, file, platform, log, slots, sweep)] = (file, log)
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
        queue_code = sweep.finish()
        timings = sweep.root / "timings.json"
        if timings.exists():
            write_results(results, json.loads(timings.read_text()))
    if queue_code:
        print(f"::error::task-submit exit={queue_code}", flush=True)
    return int(queue_code != 0 or "fail" in results.values())


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit(main())
    if sys.argv[1] == "--matrix":
        print(json.dumps(device_matrix(zip(sys.argv[2::2], sys.argv[3::2], strict=True))))
        sys.exit(0)
    parser = argparse.ArgumentParser(description="Run the four-card device sweep.")
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("-d", required=True)
    args = parser.parse_args()
    sys.exit(execute_sweep(args.sweep, [int(device) for device in args.d.split(",")]))
