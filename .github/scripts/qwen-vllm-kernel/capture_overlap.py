# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bounded, runner-owned staging resources and producer identity proofs.

Event factories are injected so ownership can be tested independently of NPU
availability. A recorded completion protects both the pinned snapshots and
the metadata reads performed by Kernel staging; it does not wait for replay.
"""

from dataclasses import dataclass, field


def replay_barrier_required(slot_present, overlap_eligible, record_verified, kernel_closed, params):
    return (not slot_present or not overlap_eligible or not record_verified or kernel_closed
            or (params is not None and any(any(getattr(params, key, {}).values())
                                             for key in ("attn_params", "handles", "events"))))


@dataclass(eq=False)
class StageSlot:
    ready: object
    done: object
    snapshots: list = field(default_factory=list)
    sequence: int = 0
    pending: bool = False
    leased: bool = False
    ready_recorded: bool = False
    done_recorded: bool = False


class StageRing:
    def __init__(self, event_factory, capacity=4):
        if capacity < 2:
            raise ValueError("staging requires at least two slots")
        self.slots = [StageSlot(event_factory(), event_factory()) for _ in range(capacity)]
        self.anchor = None
        self.identity = None
        self.sequence = 0
        self.epoch = 0
        self.closed = False

    @property
    def slot_count(self):
        return len(self.slots)

    def acquire(self, stream, generation):
        if self.closed:
            raise RuntimeError("staging ring is closed")
        identity = (stream, generation)
        if identity != self.identity:
            self.invalidate("stream or graph generation")
            self.identity = identity
        for slot in self.slots:
            if slot.leased:
                continue
            if slot.pending and not slot.done.query():
                continue
            slot.pending = False
            slot.leased = True
            slot.ready_recorded = False
            slot.done_recorded = False
            self.sequence += 1
            slot.sequence = self.sequence
            return slot
        return None

    def staged(self, slot, stream):
        if self.closed or not slot.leased:
            raise RuntimeError("staging slot is not leased")
        slot.done.record(stream)
        slot.done_recorded = True
        slot.pending = True
        slot.leased = False
        self.anchor = slot.done

    def invalidate(self, reason):
        self.anchor = None
        self.epoch += 1

    def wait_pending(self, stream):
        """Order a changed stream after all previous staging consumers."""
        for slot in self.slots:
            if slot.done_recorded:
                stream.wait_event(slot.done)
            elif slot.ready_recorded:
                stream.wait_event(slot.ready)

    def drain(self):
        """Explicit teardown/backpressure path; never used by normal overlap."""
        for slot in self.slots:
            if slot.done_recorded:
                slot.done.synchronize()
            elif slot.ready_recorded:
                slot.ready.synchronize()
            slot.pending = False
            slot.leased = False
        self.invalidate("drain")

    def close(self):
        if not self.closed:
            self.drain()
            self.closed = True


class IdentityProof:
    """A permit issued by the index producer, tied to one preparation step."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.indices = None
        self.rows = 0
        self.sequence = None
        self.version = None

    @staticmethod
    def _version(indices):
        try:
            return getattr(indices, "_version", None)
        except RuntimeError:
            return None

    def produced(self, indices, scheduled, query_starts, sequence):
        self.clear()
        rows = len(scheduled)
        if rows and all(count == 1 for count in scheduled) and tuple(query_starts) == tuple(range(rows + 1)):
            self.indices = indices
            self.rows = rows
            self.sequence = sequence
            self.version = self._version(indices)

    def matches(self, indices, rows, sequence):
        return (self.version is not None and self.indices is indices and self.rows == rows and self.sequence == sequence
                and self.version == self._version(indices))
