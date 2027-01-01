# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pipeline fixed-plan decode with ordered updates to resident state."""

from collections import deque
from collections.abc import Callable
from math import isfinite
from time import monotonic_ns, sleep
from typing import NamedTuple, Protocol


class ReplayGap(NamedTuple):
    """After the isolated first step, drain each burst before delaying the next submission."""

    burst_steps: int = 0
    pause_ms: float = 0.0

    def mode(self, pipelined: bool) -> str:
        if not self.burst_steps:
            return "ordered_two_inflight" if pipelined else "synchronous"
        return "paced_bursts" if self.burst_steps > 1 and pipelined else "paced_single"

    def starts_burst(self, index: int) -> bool:
        return self.burst_steps > 0 and index > 0 and (index - 1) % self.burst_steps == 0

    def wait_after(self, returned_ns: int) -> None:
        if self.pause_ms:
            remaining = self.pause_ms / 1000 - (monotonic_ns() - returned_ns) / 1e9
            if remaining > 0:
                sleep(remaining)


def parse_device_gap(value: str | float) -> str:
    """Use one canonical value in CLI, config, worker requests and resume keys."""
    if value in ("off", "auto"):
        return value
    if type(value) in (int, float, str):
        try:
            ms = float(value)
        except (ValueError, OverflowError):
            pass
        else:
            if isfinite(ms) and ms >= 0:
                return str(ms) if ms else "off"
    raise ValueError("device_gap must be off, auto or a finite nonnegative number of milliseconds")


def replay_gap(policy: str, batch: int) -> ReplayGap:
    if policy == "off":
        return ReplayGap()
    if policy != "auto":
        return ReplayGap(1, float(policy))
    # A5 128K replay, indexed by requests per physical card.
    if batch <= 32:
        return ReplayGap()
    if batch <= 64:
        return ReplayGap(3, 6.0)
    if batch <= 128:
        return ReplayGap(1, 7.0)
    return ReplayGap(1, 23.0)


class _Dispatch(Protocol):
    def result(self) -> None: ...


def replay_steps(
    count: int,
    submit: Callable[[int, int], _Dispatch],
    consume: Callable[[int, int, float], None],
    *,
    gap: ReplayGap = ReplayGap(),
) -> list[int]:
    """Submit at most two ordered steps and validate in submission order.

    The first and last checks can read live device state, so both run with
    no outstanding work. Between them, only the completed Host slot is read.
    The caller must preserve device execution order on the shared KV history.
    """
    if count < 1:
        raise ValueError("Replay needs at least one step")
    pending: deque[_Dispatch] = deque()
    results: list[int] = []
    start = monotonic_ns()
    try:
        for index in range(count):
            if not pending:
                # Never sleep with the next step already queued. Include validation
                # and any remaining pause in the result-to-result interval.
                if gap.starts_burst(index):
                    gap.wait_after(results[-1])
                pending.append(submit(index, index % 2))
            if 0 < index < count - 1 and not gap.starts_burst(index + 1):
                pending.append(submit(index + 1, (index + 1) % 2))
            pending.popleft().result()
            ready = monotonic_ns()
            results.append(ready)
            consume(index, index % 2, (ready - start) / 1_000_000)
            start = ready
    except BaseException as error:
        # A rejected submit leaves the older handle. A failed result or
        # validation leaves the younger one. Drain it before buffers retire.
        if pending:
            try:
                pending.popleft().result()
            except BaseException as drain_error:
                raise error from drain_error
        raise
    return results
