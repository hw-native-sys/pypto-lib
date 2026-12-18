# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host table gather and dispatch lifetime for the A5 Engram sidecar."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from ctypes import addressof, c_char
from functools import lru_cache
from mmap import ACCESS_READ, mmap
from threading import Lock

import numpy as np
import torch

from .config import FLASH, T_PAD

HASH_COLS = (FLASH.engram_max_ngram_size - 1) * FLASH.engram_n_heads
HEAD_DIM = FLASH.engram_head_dim
LOOKUP_ROWS = T_PAD * HASH_COLS
CONTROL_ROWS = 4
WINDOW_ROWS = CONTROL_ROWS + 2 * LOOKUP_ROWS
STATUS_OFFSET = 30


@lru_cache(maxsize=1)
def _decode_lut():
    """Map the two checkpoint bytes directly to the rounded BF16 bits."""
    payload = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    codes = torch.arange(256, dtype=torch.int32)
    scales = torch.ldexp(torch.ones(256), codes - 127)
    scales[0] = 2.0**-127
    scales[255] = float("nan")
    return (payload[:, None] * scales).bfloat16().view(torch.uint16).numpy()


@contextmanager
def open_engram_tables(payloads, scales, shard_rows):
    """Map existing packed files or borrow CPU tensors in rank order."""
    row_count = 2 * shard_rows
    with ExitStack() as resources:

        def view(source, width):
            if isinstance(source, torch.Tensor):
                if source.device.type != "cpu" or source.dtype != torch.uint8 or not source.is_contiguous():
                    raise ValueError("Engram tensors must be contiguous CPU UINT8")
                return source.numpy().reshape(-1)[: row_count * width].reshape(row_count, width)
            mapping = resources.enter_context(mmap(source.fileno(), row_count * width, access=ACCESS_READ))
            return np.ndarray((row_count, width), dtype=np.uint8, buffer=mapping)

        payload_views = tuple(view(source, HEAD_DIM) for source in payloads)
        scale_views = tuple(view(source, HEAD_DIM // 32) for source in scales)
        if not payload_views or len(payload_views) != len(scale_views):
            raise ValueError("Engram payload and scale shard lists must cover the same ranks")
        yield payload_views, scale_views


def gather_engram_rows(ids, bank, tables, out):
    """Gather one layer's BF16 rows from the rank-sharded checkpoint."""
    payloads, scales = tables
    shard_rows = payloads[0].shape[0] // 2
    if (ids >= shard_rows * len(payloads)).any():
        raise ValueError("Engram ID exceeds the table size")
    out.fill(0)
    active = np.flatnonzero(ids >= 0)
    owners, offsets = np.divmod(ids[active], shard_rows)
    offsets += bank * shard_rows
    decode = _decode_lut()
    for owner in np.unique(owners):
        selected = owners == owner
        rows = offsets[selected]
        payload = payloads[owner][rows]
        codes = scales[owner][rows].repeat(32, axis=1)
        out[active[selected]] = decode[payload, codes]


def sidecar_include_dirs():
    """Resolve the installed sidecar C++ headers alongside the Python binding."""
    from simpler_setup.environment import PROJECT_ROOT

    try:
        from simpler.sidecar import sidecar_open  # noqa: F401
    except ImportError as error:
        raise RuntimeError("--engram-prefetch requires the Simpler A5 sidecar runtime") from error

    root = PROJECT_ROOT / "src"
    return root / "common/platform/include", root / "a5/platform/include"


class EngramSidecar:
    """Serve one ring per rank over a retained A5 Host window."""

    def __init__(self, tables):
        from _task_interface import _SidecarHost
        from simpler.sidecar import SidecarResult

        self.tables = tables
        self.host_type = _SidecarHost
        self.result = SidecarResult
        self.control_bytes = CONTROL_ROWS * HEAD_DIM * 2
        if _SidecarHost.storage_bytes(0, 0) > self.control_bytes:
            raise RuntimeError("Engram window cannot hold the Simpler sidecar control region")
        _decode_lut()
        self.dispatch_lock = Lock()
        self.pool = ThreadPoolExecutor(max_workers=len(tables[0]), thread_name_prefix="engram-sidecar")
        self.mappings = []
        self.pending = []
        self.ids = None

    def _serve(self, ring, rows, ids):
        tickets = []
        try:
            # The host already owns both hash banks when the step is armed.
            # Stage their rows while the decode graph is being dispatched.
            for bank in range(2):
                gather_engram_rows(ids[bank], bank, self.tables, rows[bank])
            for bank in range(2):
                while True:
                    result, request = ring.sidecar_take(1_000_000)
                    if result != self.result.TIMEOUT:
                        break
                if result == self.result.CANCELLED:
                    return tickets
                if result != self.result.READY:
                    raise RuntimeError(f"Engram sidecar request failed ({result})")
                ticket, opcode, data = request
                if opcode != bank or data:
                    raise RuntimeError(f"Unexpected Engram sidecar request for bank {opcode}")
                result = ring.sidecar_reply(ticket, 0, b"")
                if result == self.result.CANCELLED:
                    return tickets
                if result != self.result.READY:
                    raise RuntimeError(f"Engram sidecar reply failed ({result})")
                tickets.append(ticket)
        except BaseException:
            ring.sidecar_cancel()
            raise
        return tickets

    def _arm(self):
        for (shm, offset), ids in zip(self.mappings, self.ids, strict=True):
            with memoryview(shm.buf)[offset : offset + self.control_bytes] as control:
                ring = self.host_type(addressof(c_char.from_buffer(control)), len(control), 0, 0)
            rows = np.ndarray(
                (2, LOOKUP_ROWS, HEAD_DIM),
                dtype=np.uint16,
                buffer=shm.buf,
                offset=offset + self.control_bytes,
            )
            self.pending.append((ring, self.pool.submit(self._serve, ring, rows, ids)))

    def _retire(self, *, check):
        pending, self.pending = self.pending, []
        for ring, _ in pending:
            ring.sidecar_cancel()

        error = None
        for ring, future in pending:
            try:
                tickets = future.result()
                if check and (
                    len(tickets) != 2 or not all(ring.sidecar_consumed(ticket) for ticket in tickets)
                ):
                    raise TimeoutError("A5 did not consume both Engram sidecar replies")
            except Exception as failure:
                if error is None:
                    error = failure
            finally:
                ring.sidecar_close()
        if check and error is not None:
            raise error

    def _initialize(self, domain, name):
        offset, nbytes = domain.buffer_range(name)
        if nbytes < WINDOW_ROWS * HEAD_DIM * 2:
            raise ValueError("A5 Engram Host window is smaller than its two slots")
        self.mappings = [
            (domain.member(rank).buffers[name].shm, offset) for rank in range(len(self.tables[0]))
        ]
        self._arm()

    @contextmanager
    def bind(self, worker, compiled, buffer_name):
        """Extend the existing L3 domain initializer to launch the rank services."""
        state = worker._states[compiled]
        entry = state["entry_fn"]

        def launch(*args, _domain_provider, **kwargs):
            if self.pending:
                self._retire(check=True)
            if self.mappings:
                self._arm()

            def with_sidecar(**allocation):
                names = [
                    spec.name for spec in allocation["buffers"] if spec.name.startswith(buffer_name + "__")
                ]
                if names and not self.mappings:
                    (name,) = names
                    allocation["initializer"] = lambda domain: self._initialize(domain, name)
                return _domain_provider(**allocation)

            return entry(*args, _domain_provider=with_sidecar, **kwargs)

        state["entry_fn"] = launch
        try:
            yield self
        finally:
            try:
                self._retire(check=False)
            finally:
                state["entry_fn"] = entry
                self.mappings.clear()
                self.pool.shutdown()

    def run(self, worker, compiled, *args, ids, config=None):
        """Launch a step with the already-hashed IDs and verify both acknowledgements."""
        rank_count = len(self.tables[0])
        if (
            ids.dtype != torch.int32
            or ids.device.type != "cpu"
            or ids.shape != (rank_count, 2 * LOOKUP_ROWS, 1)
        ):
            raise ValueError("Engram sidecar expects rank-major, layer-major CPU INT32 IDs")
        with self.dispatch_lock:
            self.ids = ids.detach().numpy().reshape(rank_count, 2, LOOKUP_ROWS).copy()
            try:
                worker.run(compiled, *args, config=config)
            except BaseException:
                self._retire(check=False)
                raise
            else:
                if len(self.pending) != rank_count:
                    raise RuntimeError("Decode did not bind the Engram sidecar Host window")
                self._retire(check=True)
            finally:
                self.ids = None
