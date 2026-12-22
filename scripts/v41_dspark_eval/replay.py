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
from time import monotonic_ns
from typing import Protocol


class _Dispatch(Protocol):
    def result(self) -> None: ...


def replay_steps(
    count: int,
    submit: Callable[[int, int], _Dispatch],
    consume: Callable[[int, int, float], None],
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
                # Start the first step alone, then prime the two-slot pipeline.
                pending.append(submit(index, index % 2))
            if 0 < index < count - 1:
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
