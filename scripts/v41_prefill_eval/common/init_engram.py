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


def fill_domain(worker, domain, *, chunk_bytes=32 << 20):
    """Fill device-space buffers through Simpler's synchronous host-to-device copies."""
    native = domain._native
    runtime = worker._w
    specs = {s.name: s for s in domain.buffers}
    wanted = {"engram_payload": (256, 0x20), "engram_scales": (8, 0x7F)}
    assert wanted.keys() <= specs.keys() and domain._memory_source == "device"
    assert chunk_bytes % 64 == 0 and chunk_bytes >= 64
    assert len(domain.members) == 8
    start = time.monotonic()
    report = []
    for name, (width, value) in wanted.items():
        spec = specs[name]
        assert len(spec.shape) == 2 and spec.shape[-1] == width and spec.dtype.get_byte() == 1, repr(spec)
        size = math.prod(spec.shape)
        _, allocated = native.buffer_range(name)
        assert allocated >= size and size >= 64
        print(
            f"[ENGRAM] prepare {name} on {len(domain.members)} ranks, bytes/rank={size}, fill=0x{value:02x}",
            flush=True,
        )
        stage = runtime.create_buffer(min(size, chunk_bytes))
        try:
            # All workers read the same immutable staging area, dedicated to this one fill value.
            stage.shm.buf[: min(size, chunk_bytes)] = bytes([value]) * min(size, chunk_bytes)

            def initialize(rank):
                device = native.local_context(rank).buffers[name]
                assert device.nbytes >= size
                for offset in range(0, size, chunk_bytes):
                    runtime.copy_to(device, stage, dst_offset=offset, nbytes=min(size - offset, chunk_bytes))
                return rank

            with ThreadPoolExecutor(max_workers=len(domain.members)) as pool:
                initialized = list(pool.map(initialize, range(len(domain.members))))
        finally:
            runtime.release_buffer(stage)
        # Use a separate readback buffer to catch accidentally skipped transfers.
        check = runtime.create_buffer(64)
        try:
            for rank in initialized:
                device = native.local_context(rank).buffers[name]
                for offset in sorted({0, (size // 128) * 64, size - 64}):
                    check.shm.buf[:64] = bytes([0]) * 64
                    runtime.copy_from(check, device, src_offset=offset, nbytes=64)
                    if bytes(check.shm.buf[:64]) != bytes([value]) * 64:
                        raise AssertionError(f"Engram readback failed at rank {rank} {name} offset {offset}")
        finally:
            runtime.release_buffer(check)
        report.append(dict(name=name, byte=value, bytes_per_rank=size, ranks=initialized))
    print(
        f"[ENGRAM] filled and read back {len(report)} retained buffers on {len(domain.members)} devices before dispatch in {time.monotonic() - start:.2f}s",
        flush=True,
    )
    return report


def fill_checkpoint_domain(worker, domain, lookup):
    """Upload only the live rows. Verify each FP8 payload and each scale by readback."""
    import torch

    plan = torch.load(lookup / "map.pt", weights_only=True, map_location="cpu", mmap=True)
    runtime = worker._w
    native = domain._native
    specs = {s.name: s for s in domain.buffers}
    if len(domain.members) != 8 or domain._memory_source != "device":
        raise ValueError("Expected a local EP8 device domain")
    report = []
    for name, field, width in (("engram_payload", "weight", 256), ("engram_scales", "scale", 8)):
        spec = specs[name]
        if list(spec.shape) != [2 * 24003584, width] or spec.dtype.get_byte() != 1:
            raise ValueError(f"Unexpected {name} geometry")
        checked = 0
        for i, layer in enumerate(plan["layer_ids"]):
            bank = torch.load(lookup / f"layer-{layer}.pt", weights_only=True, map_location="cpu", mmap=True)
            rows = bank[field]
            if rows.dtype != torch.uint8 or rows.shape != (len(plan["keys"][i]), width):
                raise ValueError("Invalid compact checkpoint bank")
            for owner in range(4):
                start, stop = plan["starts"][i][owner : owner + 2]
                slab = rows[start:stop].numpy().reshape(-1)
                if stop - start > 24003584 or not len(slab):
                    raise ValueError("Engram shard does not fit")
                # Only the final scale chunk can require alignment padding.
                for first in range(0, len(slab), 32 << 20):
                    data = slab[first : first + (32 << 20)]
                    size = (len(data) + 63) // 64 * 64
                    offset = i * 24003584 * width + first
                    buf = runtime.create_buffer(size)
                    try:
                        for rank in (owner, owner + 4):
                            dst = native.local_context(rank).buffers[name]
                            buf.shm.buf[: len(data)] = memoryview(data)
                            runtime.copy_to(dst, buf, dst_offset=offset, nbytes=size)
                            buf.shm.buf[:size] = bytes(size)
                            runtime.copy_from(buf, dst, src_offset=offset, nbytes=size)
                            if buf.shm.buf[: len(data)] != memoryview(data):
                                raise RuntimeError(f"Engram verification failed for {name} rank {rank}")
                            checked += len(data)
                    finally:
                        runtime.release_buffer(buf)
        print(f"[ENGRAM] Verified {checked} checkpoint bytes for {name}", flush=True)
        report.append(dict(name=name, checkpoint_bytes=checked, ranks=list(range(8))))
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
