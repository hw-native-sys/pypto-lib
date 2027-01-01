# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Warm the daily A5 inputs on CPU and maintain a live readiness marker."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import errno
import json
import math
import mmap
import os
from pathlib import Path
import resource
import signal
import stat
from tempfile import NamedTemporaryFile
from threading import Event
import time

import numpy as np


def inputs(suite: str, checkpoint: Path, weights: Path) -> list[Path]:
    files = [checkpoint / f"model-{rank:05d}-of-00048.safetensors" for rank in (47, 48)]
    if suite == "throughput":
        backbone = weights / "shared_backbone"
        routed = weights / "routed" / "ep64_eplb1_t48x7_d16x3"
        for key in ("heads_and_engram", "backbone_layers", "draft_shared"):
            files.append(backbone / f"{key}.safetensors")
        files.extend(routed / f"rank{rank}.safetensors" for rank in range(8))
    else:
        # The native TP8 v1 pack has 90 inputs with two shared aliases.
        packed = list(weights.glob("*.bin"))
        if len(packed) != 88:
            raise ValueError(f"Expected 88 native TP8 weight files, found {len(packed)}")
        files.extend(sorted(packed, key=lambda path: -path.stat().st_size))
    return files


def identity(info: os.stat_result) -> tuple[int, ...]:
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError("Expected a nonempty regular input file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class _Stopped(Exception):
    """Cooperative shutdown between file reads."""


def read_range(fd: int, start: int, end: int, check_stop) -> int:
    """Check every byte, refilling short or cold reads, including the final partial block."""
    nowait = getattr(os, "RWF_NOWAIT", 0)
    buf = memoryview(bytearray(min(256 << 10, end - start)))
    cold = 0
    while start < end:
        check_stop()
        size = min(len(buf), end - start)
        got = 0
        if nowait:
            try:
                got = os.preadv(fd, [buf[:size]], start, nowait)
            except BlockingIOError:
                pass
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                    raise
                # Unsupported file systems use the full scan's physical input counter.
                nowait = 0
            if nowait:
                cold += size - got
        while got < size:
            n = os.preadv(fd, [buf[got:size]], start + got)
            if n == 0:
                raise EOFError("Input truncated during warmup")
            got += n
        start += size
    return cold


def warm(paths: list[Path], ready: Path, stop: Event, deadline: float) -> None:
    """Keep mappings evictable. A page touch primes readahead, then a full read verifies residency."""
    def check_stop():
        if stop.is_set() or time.monotonic() >= deadline:
            raise _Stopped

    def disk_read():
        return resource.getrusage(resource.RUSAGE_SELF).ru_inblock * 512

    with ExitStack() as stack:
        fingerprints = {}
        work = []
        total = 0
        for path in paths:
            check_stop()
            file = stack.enter_context(path.open("rb", buffering=0))
            fd = file.fileno()
            fingerprints[path] = identity(os.fstat(fd))
            size = fingerprints[path][2]
            total += size
            mapping = stack.enter_context(mmap.mmap(fd, 0, access=mmap.ACCESS_READ))
            for offset in range(0, size, 256 << 20):
                work.append((fd, mapping, offset, min(size, offset + (256 << 20))))

        # At most 128 MiB of transient short reads per complete pass, all refilled.
        limit = min(128 << 20, total // 2000)

        def touch(chunk):
            _, mapping, start, end = chunk
            for offset in range(start, end, 32 << 20):
                check_stop()
                size = min(32 << 20, end - offset)
                np.bitwise_or.reduce(np.frombuffer(mapping, np.uint8, size, offset)[::mmap.PAGESIZE])
                if disk_read() - start_io > limit and ready.exists():
                    ready.unlink(missing_ok=True)

        def verify(chunk):
            fd, _, start, end = chunk
            return read_range(fd, start, end, check_stop)

        print(f"Warming {len(paths)} files ({total / 2**30:.2f} GiB)", flush=True)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=4))
        stack.callback(stop.set)
        while True:
            check_stop()
            start_io = disk_read()
            for _ in pool.map(touch, work):
                pass
            # mincore can report every page resident for shared read-only checkpoints.
            # Include filesystem input during the check even when NOWAIT is unavailable.
            before = disk_read()
            missed = sum(pool.map(verify, work))
            disk = disk_read() - before
            if any(identity(p.stat()) != saved for p, saved in fingerprints.items()):
                raise ValueError("Weight cache changed while warming")
            check_stop()
            hot = max(missed, disk) <= limit
            print(f"Ready={hot} checked={total} refill={missed} disk_read={disk} bytes", flush=True)
            if hot:
                with NamedTemporaryFile("w", dir=ready.parent, delete=False) as marker:
                    json.dump(dict(pid=os.getpid(), checked=total, refill=missed, disk_read=disk), marker)
                Path(marker.name).replace(ready)
            else:
                ready.unlink(missing_ok=True)
            stop.wait(min(75 if hot else 5, max(0, deadline - time.monotonic())))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("throughput", "lowlat"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--timeout", type=float, required=True, help="Maximum lifetime in seconds")
    parser.add_argument("--ready", type=Path, required=True, help="Private, per-run readiness marker")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if any(args.ready.resolve().is_relative_to(root.resolve()) for root in (args.checkpoint, args.weights)):
        parser.error("--ready must be outside the input directories")
    stop = Event()
    deadline = time.monotonic() + args.timeout
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    args.ready.parent.mkdir(parents=True, exist_ok=True)
    args.ready.unlink(missing_ok=True)
    try:
        paths = inputs(args.suite, args.checkpoint, args.weights)
        warm(paths, args.ready, stop, deadline)
    except _Stopped:
        pass
    finally:
        args.ready.unlink(missing_ok=True)
    return 124 if time.monotonic() >= deadline else 0


if __name__ == "__main__":
    raise SystemExit(main())
