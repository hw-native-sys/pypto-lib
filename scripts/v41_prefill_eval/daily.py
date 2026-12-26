# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run a fresh daily sweep. Keep logs and verified summaries after releasing staging memory."""

from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from provision import HERE, git
from publish import BEIJING, REPORTS, publish


def save_logs(work, out):
    for pattern in (
        "*.log",
        "pypto-real-*/*.log",
        "pypto-real-*/task-*",
        "real-di/real-*/task-*",
        "real-di/real-*/task.log",
        "real-di/dataset.json",
        "real-di/fixed-input.json",
        "real-di/prompt-[1-7].json",
        "natural/lookup.log",
        "natural/real-di/real-4096/task*",
        "natural/pypto-real-4k/*.log",
        "natural/pypto-real-4k/task-*",
        "versions.json",
        "result.md",
        "host-traces/*.json",
        *REPORTS,
        "deepinfer-megamoe.csv",
    ):
        for src in work.glob(pattern):
            dest = out / src.relative_to(work)
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(src, dest)


def wait_for_room(stage, scratch):
    # A full tmpfs staging needs another 80 GiB during CPU preparation.
    deadline = time.monotonic() + 7200
    while True:
        mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) << 10
        needed = 490 if stage.is_relative_to("/dev/shm") else 150
        if (
            mem >= needed << 30
            and shutil.disk_usage(stage).free >= 325 << 30
            and shutil.disk_usage("/dev/shm").free >= (415 if needed == 490 else 90) << 30
            and shutil.disk_usage(scratch).free >= 60 << 30
        ):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Insufficient host memory or space for prefill")
        time.sleep(60)


def daily(args):
    state = args.state.resolve()
    cache = args.cache.resolve()
    stage = args.stage.resolve()
    for root in (state, cache, stage):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state / "daily.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if git(HERE, "rev-parse", "HEAD") != (state / "driver.sha").read_text().strip() or git(
            HERE, "status", "--porcelain", "--", ".", "../v41_dataset", "../v41_runtime.py"
        ):
            raise RuntimeError("Unexpected prefill driver revision or local changes")
        stamp = datetime.now(BEIJING)
        out = state / "run" / stamp.strftime("%Y-%m-%d")
        if args.check_only:
            out = state / "checks" / stamp.strftime("%Y%m%d-%H%M%S")
        out.mkdir(parents=True)

        def status(phase, **more):
            temp = out / ".status"
            record = {"phase": phase, "time": datetime.now(BEIJING).isoformat(), **more}
            temp.write_text(json.dumps(record, indent=2) + "\n")
            temp.replace(out / "status.json")
            print(record, flush=True)

        status("initializing")
        try:
            with (
                TemporaryDirectory(dir=cache, prefix="run-") as tmp,
                TemporaryDirectory(dir=stage, prefix="prefill-") as bank,
            ):
                work = Path(tmp) / "work"
                env = {**os.environ, "PREFILL_STAGE_ROOT": bank, "PYTHONDONTWRITEBYTECODE": "1"}
                env.pop("PREFILL_CHIP_SWIMLANE", None)
                try:
                    actions = (
                        ["prepare"]
                        if args.check_only
                        else ["prepare", "compile", "stage", "capture", "replay", "accuracy", "report"]
                    )
                    for action in actions:
                        status(action)
                        if action == "stage":
                            wait_for_room(stage, cache)
                        with (out / f"{action}.log").open("w") as stream:
                            subprocess.run(
                                [
                                    sys.executable,
                                    "-u",
                                    HERE / "eval.py",
                                    action,
                                    "--workdir",
                                    work,
                                    "--sources",
                                    cache / "sources",
                                ],
                                env=env,
                                check=True,
                                stdout=stream,
                                stderr=subprocess.STDOUT,
                            )
                finally:
                    save_logs(work, out)
            if args.check_only:
                status("checked")
            elif args.refresh:
                status("publish")
                url = publish(out, state)
                status("published", url=url)
            else:
                status("verified")
        except Exception as exc:
            previous = json.loads((out / "status.json").read_text())
            status("failed", step=previous["phase"], error=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("state", "cache", "stage"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Sync, build and provision without hardware")
    mode.add_argument(
        "--refresh", action="store_true", help="Refresh the installed prefill comment after verification"
    )
    os.umask(0o077)
    daily(parser.parse_args())


if __name__ == "__main__":
    main()
