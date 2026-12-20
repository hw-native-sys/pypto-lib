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
                audit.extend(fill_domain(worker, domain))
            except BaseException:
                domain.release()
                raise
        return domain

    DistributedWorker.create_comm_domain = create
    return audit
