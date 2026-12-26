# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Initialize only the retained Engram device domain, before any model dispatch."""

import math
import time
from concurrent.futures import ThreadPoolExecutor
from functools import wraps


_SHARD_ROWS = 24_003_584
_FIELDS = (("engram_payload", "weight", 256, 0x20), ("engram_scales", "scale", 8, 0x7F))


def _windows(domain):
    """Group the two logical fields according to the selected model's external ABI."""
    specs = {s.name: s for s in domain.buffers}
    if len(domain.members) != 8 or domain._memory_source != "device":
        raise ValueError("Expected a local EP8 device domain")
    fields = [(_FIELDS[0],), (_FIELDS[1],)] if "engram_scales" in specs else [_FIELDS]
    for group in fields:
        name = group[0][0]
        width = sum(field[2] for field in group)
        spec = specs[name]
        size = 2 * _SHARD_ROWS * width
        if list(spec.shape) != [2 * _SHARD_ROWS, width] or spec.dtype.get_byte() != 1:
            raise ValueError(f"Unexpected {name} geometry")
        if domain._native.buffer_range(name)[1] < size or any(
            domain._native.local_context(rank).buffers[name].nbytes < size for rank in range(8)
        ):
            raise ValueError(f"Incomplete {name} allocation")
        yield name, group, width


def fill_domain(worker, domain, *, chunk_bytes=32 << 20):
    """Repeat a complete row pattern. A transfer never cuts a packed row in two."""
    native = domain._native
    runtime = worker._w
    start = time.monotonic()
    report = []
    for name, fields, width in _windows(domain):
        size = 2 * _SHARD_ROWS * width
        block = math.lcm(width, 64)
        pattern = b"".join(bytes([value]) * n for _, _, n, value in fields)
        stride = min(size, chunk_bytes // block * block)
        if not stride or size % (block * 2):
            raise ValueError("Invalid Engram staging geometry")
        stage = runtime.create_buffer(stride)
        try:
            stage.shm.buf[:stride] = pattern * (stride // width)

            def initialize(rank):
                device = native.local_context(rank).buffers[name]
                for offset in range(0, size, stride):
                    runtime.copy_to(device, stage, dst_offset=offset, nbytes=min(size - offset, stride))
                return rank

            with ThreadPoolExecutor(max_workers=8) as pool:
                initialized = list(pool.map(initialize, range(8)))
        finally:
            runtime.release_buffer(stage)
        check = runtime.create_buffer(block)
        try:
            for rank in initialized:
                device = native.local_context(rank).buffers[name]
                for offset in (0, size // 2 - block, size // 2, size - block):
                    check.shm.buf[:block] = bytes(block)
                    runtime.copy_from(check, device, src_offset=offset, nbytes=block)
                    if bytes(check.shm.buf[:block]) != pattern * (block // width):
                        raise AssertionError(f"Engram readback failed at rank {rank} {name} offset {offset}")
        finally:
            runtime.release_buffer(check)
        for field, _, n, value in fields:
            report.append(dict(name=field, byte=value, bytes_per_rank=2 * _SHARD_ROWS * n,
                               ranks=initialized, buffer=name, row_bytes=width))
    print(f"[ENGRAM] Filled and verified both fields on eight devices in {time.monotonic() - start:.2f}s", flush=True)
    return report


def fill_checkpoint_domain(worker, domain, lookup):
    """Upload only the live rows. Verify each FP8 payload and scale on both replicas."""
    import torch

    plan = torch.load(lookup / "map.pt", weights_only=True, map_location="cpu", mmap=True)
    runtime = worker._w
    native = domain._native
    report = []
    if list(plan["layer_ids"]) != [1, 14]:
        raise ValueError("Unexpected Engram layer order")
    for name, fields, width in _windows(domain):
        row_limit = ((32 << 20) // (8 * width)) * 8
        checked = 0
        for i, layer in enumerate(plan["layer_ids"]):
            bank = torch.load(lookup / f"layer-{layer}.pt", weights_only=True, map_location="cpu", mmap=True)
            for _, field, n, _ in fields:
                if bank[field].dtype != torch.uint8 or bank[field].shape != (len(plan["keys"][i]), n):
                    raise ValueError("Invalid compact checkpoint bank")
            for owner in range(4):
                start, stop = map(int, plan["starts"][i][owner : owner + 2])
                if not 0 < stop - start <= _SHARD_ROWS:
                    raise ValueError("Engram shard does not fit")
                for first in range(start, stop, row_limit):
                    end = min(stop, first + row_limit)
                    rows = bank[fields[0][1]][first:end]
                    if len(fields) == 2:
                        from engram import pack_engram_table

                        scales = bank["scale"][first:end]
                        packed = pack_engram_table(rows, scales)
                        if not torch.equal(packed[:, :256], rows) or not torch.equal(packed[:, 256:], scales):
                            raise ValueError("Packed Engram row differs from its checkpoint fields")
                        rows = packed
                    data = memoryview(rows.contiguous().numpy().reshape(-1))
                    size = (len(data) + 63) // 64 * 64
                    offset = (i * _SHARD_ROWS + first - start) * width
                    assert offset % 64 == 0 and offset + size <= (i + 1) * _SHARD_ROWS * width
                    buf = runtime.create_buffer(size)
                    try:
                        for rank in (owner, owner + 4):
                            dst = native.local_context(rank).buffers[name]
                            buf.shm.buf[:len(data)] = data
                            if size > len(data):
                                buf.shm.buf[len(data):size] = bytes(size - len(data))
                            runtime.copy_to(dst, buf, dst_offset=offset, nbytes=size)
                            buf.shm.buf[:size] = bytes(size)
                            runtime.copy_from(buf, dst, src_offset=offset, nbytes=size)
                            if buf.shm.buf[:len(data)] != data:
                                raise RuntimeError(f"Engram verification failed for {name} rank {rank}")
                            checked += end - first
                    finally:
                        runtime.release_buffer(buf)
        if checked != 2 * sum(map(len, plan["keys"])):
            raise ValueError("Incomplete Engram checkpoint readback")
        for field, _, n, _ in fields:
            print(f"[ENGRAM] Verified {checked * n} checkpoint bytes for {field}", flush=True)
            report.append(dict(name=field, checkpoint_bytes=checked * n, ranks=list(range(8)),
                               buffer=name, row_bytes=width))
    return report


def adapt_worker(worker, validator):
    """Drop only the obsolete disabled flag for runtimes that explicitly reject it."""
    if validator is None:
        return
    try:
        validator({"enable_sdma": False})
    except TypeError as exc:
        if str(exc) != "Worker no longer accepts enable_sdma":
            raise
    else:
        return

    original = worker.__init__

    @wraps(original)
    def initialize(self, *args, **options):
        if options.get("enable_sdma") is False:
            del options["enable_sdma"]
        original(self, *args, **options)

    worker.__init__ = initialize


def install_engram_initializer():
    """Call once in the run-side process before executing the prefill script. Returns audit records."""
    from pypto.runtime.distributed_runner import DistributedWorker

    import simpler.worker as runtime

    adapt_worker(runtime.Worker, getattr(runtime, "_reject_unsupported_worker_options", None))
    orig = DistributedWorker.create_comm_domain
    audit = []

    @wraps(orig)
    def create(worker, *args, **kwargs):
        domain = orig(worker, *args, **kwargs)
        if any(spec.name in ("engram_payload", "engram_scales") for spec in domain.buffers):
            try:
                from pathlib import Path

                folder = Path(__file__).resolve().parent
                if (folder / "accuracy-only").is_file():
                    audit.extend(fill_checkpoint_domain(worker, domain, folder.parent / "real-di/lookup"))
                else:
                    audit.extend(fill_domain(worker, domain))
            except BaseException:
                domain.release()
                raise
        return domain

    DistributedWorker.create_comm_domain = create
    return audit
