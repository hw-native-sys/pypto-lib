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
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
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

    def __init__(self, root, host_timeout):
        self.root = root
        self.host_deadline = monotonic() + host_timeout
        self.condition = Condition()
        self.free = SWEEP_CARDS
        self.task = None

    def check_queue(self):
        code = self.task.poll() if self.task is not None else None
        stopped = self.root / "stopped"
        if stopped.exists():
            raise CancelledError(stopped.read_text())
        if code is not None:
            raise RuntimeError(f"task-submit already exited with status {code}")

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
        self.check_queue()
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
            if (directory / "ready").exists():
                self.check_queue()  # The allocation closed before claiming this request.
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
        with ExitStack() as live:
            try:
                directory = live.enter_context(self.reserve(count))
                channel.sendall(os.fsencode(directory))
                if channel.recv(32) != b"ready":
                    return
                _pin_inputs(directory, live)
                code = self.dispatch(directory, count, build_dir, log, case)
                if code:
                    raise RuntimeError(f"device worker exited with status {code}")
            except Exception as error:
                with suppress(BrokenPipeError, ConnectionResetError):
                    channel.sendall(f"error: {error}".encode()[:4096])
                if isinstance(error, CancelledError):
                    raise
                return
            channel.sendall(b"ok")
            channel.recv(1)  # Keep outputs until Golden has read them or disconnected.


def _publish(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(str(value))
    temp.replace(path)


def execute_sweep(root, devices):
    """Run ready entries on disjoint cards until the host closes this allocation."""
    if len(devices) != SWEEP_CARDS or len(set(devices)) != SWEEP_CARDS or min(devices) < 0:
        raise ValueError(f"expected {SWEEP_CARDS} distinct allocated devices, got {devices}")
    start = monotonic()
    deadline = start + int(os.environ["PYPTO_CI_DEVICE_MAX_TIME"]) - CLEANUP_SECONDS
    active = {}
    failed = False
    draining = False
    while active or (root.exists() and not (root / "done").exists()):
        for worker, (directory, assigned, case) in list(active.items()):
            code = worker.poll()
            if code is None:
                continue
            del active[worker]
            if code:
                # A failed worker can leave chip children in separate process groups.
                # Drain running peers without assigning any more cards in this allocation.
                failed = draining = True
                _publish(root / "stopped", "device sweep stopped after a worker failure")
            else:
                devices.extend(assigned)
            _publish(directory / "status", code)
            print(f"[device] {case} devices={assigned} exit={code}", flush=True)

        seconds = min(WORKER_LIMIT, int(deadline - monotonic()))
        if not draining and seconds <= 0:
            # Host comparisons and log replay can outlive the last device request.
            draining = True
            _publish(root / "stopped", "device sweep closed at the execution deadline")
            if any(root.glob("*/ready")):
                print("::error::Device sweep exhausted its execution budget with pending requests", flush=True)
                failed = True
        if draining:
            if not active:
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
                _publish(directory / "status", 1)
                continue
            del devices[:count]
            active[worker] = directory, assigned, request["case"]
        sleep(0.1)
    elapsed = monotonic() - start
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
    """Use two runners only when model entries can fill both four-card allocations."""
    jobs = []
    for platform, files in selections:
        counts = {path: device_count(path, Path(path).read_text()) for path in dict.fromkeys(files.split())}
        model_cards = sum(count for path, count in counts.items() if path.startswith("models/"))
        runners = 2 if model_cards >= 2 * SWEEP_CARDS else 1
        shards = [[] for _ in range(runners)]
        loads = [0] * runners
        # Distribute two-card models first, then fill gaps with single-card cases and examples.
        for path in sorted(counts, key=lambda p: (p.startswith("models/"), counts[p]), reverse=True):
            index = loads.index(min(loads))
            shards[index].append(path)
            loads[index] += counts[path]
        for index, shard in enumerate(shards, 1):
            if shard:
                print(f"[device][{platform}] model_cards={model_cards} shard={index}/{runners} cases={len(shard)}",
                      file=sys.stderr)
                jobs.append({"platform": platform, "shard": index, "files": " ".join(shard)})
    return jobs


def run_case(file, platform, log, slots, sweep):
    source = Path(file).read_text()
    devices = device_count(file, source)
    sweep.check_queue()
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
    remaining = int(sweep.host_deadline - monotonic())
    if remaining <= 0:
        raise TimeoutError("host sweep deadline exceeded")
    timeout = ["timeout", "-k", "10s", f"{remaining}s"]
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
                cancelled = None
                while process.poll() is None:
                    try:
                        channel, _ = listener.accept()
                        with channel:
                            sweep.serve(channel, devices, env["PYPTO_PROG_BUILD_DIR"], stream, file)
                    except CancelledError as error:
                        # Keep rejecting further dispatches until the entry exits.
                        cancelled = error
                    except (TimeoutError, BrokenPipeError, ConnectionResetError):
                        continue
                if cancelled is not None:
                    raise cancelled
                return process.returncode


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
        sweep = DeviceSweep(Path(root), int(os.environ["PYPTO_CI_HOST_TIMEOUT"]))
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
            except CancelledError as error:
                detail = str(error)
                rc = None  # Leave unserved cases missing in the daily report.
            except Exception as error:
                detail = f"{type(error).__name__}: {error}"
                rc = 1
            if rc is not None:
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
    if queue_code:
        print(f"::error::task-submit exit={queue_code}", flush=True)
    return int(queue_code != 0 or any(status != "pass" for status in results.values()))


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
