# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Capture a complete Simpler process tree before its temporary log spool disappears."""

from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile


@contextmanager
def timing_log(path: Path):
    """Retain command stderr and per-process TIMING records from exactly this invocation."""
    from pypto.runtime.bench import _capture_fd_stderr
    from simpler import task_interface

    bind = getattr(task_interface, "_native_set_host_log_directory", None)
    folder = path.parent / "host"
    if bind is not None:
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        if bind(str(folder.resolve())) != str(folder.resolve()):
            raise RuntimeError("Simpler logging was already bound before decode capture")
    with _capture_fd_stderr(path):
        yield
    if bind is not None:
        if not task_interface._flush_host_log(5000):
            raise RuntimeError("Incomplete Simpler Host logs")
        files = sorted(folder.glob("host.*.log"))
        if not files:
            raise ValueError("Missing Simpler process logs")
        shutil.copyfile(path, folder / "command.log")
        # The PyPTO parser consumes a single stream. Keep the original inode
        # for external trace retainers and include process startup markers.
        with path.open("ab") as merged:
            for source in files:
                merged.write(b"\n")
                with source.open("rb") as stream:
                    shutil.copyfileobj(stream, merged)


@contextmanager
def throughput_log(tasks: Path | None, batch: int):
    """Each batch runs in its own worker process with its own capture directory."""
    if tasks is None:
        with tempfile.TemporaryDirectory(prefix="v41-perf-strace-") as folder:
            yield Path(folder) / "strace.log"
        return
    tasks.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="traces-", dir=tasks))
    yield directory / f"b{batch}.strace.log"


@contextmanager
def accuracy_log(path: Path):
    """Collect Host records for the accuracy session without enabling chip profiling."""
    from pypto.runtime.bench import _STRACE_LOG_LEVEL
    from pypto.runtime.log_config import configure_log, current_level

    previous = current_level()
    configure_log(_STRACE_LOG_LEVEL)
    try:
        with timing_log(path):
            yield
    finally:
        configure_log(previous)
