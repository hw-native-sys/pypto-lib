# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One ordered A5 stream per rank with a mutually mapped Simpler window."""

import ctypes as ct
import json
import os
import tempfile
from pathlib import Path

import torch

_HEADER = 64 * 4 * 128
_PTR = ct.c_void_p


def _check(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} returned {status}")


def _runtime():
    path = os.getenv("KIMI_HOST_RUNTIME")
    if not path:
        path = Path(os.environ["SIMPLER_ROOT"]) / "build/lib/a5/onboard/host_build_graph/libhost_runtime.so"
    rt = ct.CDLL(str(path))
    rt.comm_init.restype = _PTR
    return rt


def _barrier(group):
    group.wait(timeout=90)


class Pair:
    """Two physical ranks. Each gathers or reduces one logical TP shard."""

    def __init__(self, rank, device, shared, root, library, capacity):
        import torch_npu  # noqa: F401

        if os.environ.get("TASK_QUEUE_ENABLE") != "0":
            raise RuntimeError("Set TASK_QUEUE_ENABLE=0 before importing torch_npu")
        self.rank = rank
        self.group = shared
        self.device = torch.device("npu", device)
        torch.npu.set_device(self.device)
        self.stream = torch.npu.Stream(device=self.device)
        torch.npu.set_stream(self.stream)
        props = torch.npu.get_device_properties(device)
        if "950" not in props.name:
            raise RuntimeError(f"Expected Ascend 950, got {props.name}")
        self.cubes = min(32, int(props.cube_core_num))
        self.vectors = min(64, int(props.vector_core_num))
        self.rt = _runtime()
        self.acl = ct.CDLL("libascendcl.so")
        self.lib = ct.CDLL(str(library))
        self.lib.run_tp.restype = None
        self.root = Path(root)
        sizes = self.share("devices", [device, self.cubes, self.vectors, capacity])
        if sizes[0][-1] != sizes[1][-1] or not 0 < capacity <= 2**31 - 1:
            raise ValueError("Both ranks must reserve the same positive payload size below 2 GiB")
        self.capacity = capacity
        self.workers = min(row[2] for row in sizes)
        print(f"Rank {rank} device {device} {props.name} Cube {self.cubes} Vector {self.vectors}", flush=True)
        self.context = _PTR()
        self.address = _PTR()
        current = _PTR()
        _check(self.acl.aclrtGetCurrentContext, ct.byref(current))
        self.handle = _PTR(self.rt.comm_init(rank, 2, _PTR(self.stream.npu_stream), os.fsencode(self.root / "root")))
        if not self.handle:
            raise RuntimeError("Could not create the two-rank HCCL domain")
        _check(self.acl.aclrtSetCurrentContext, current)
        size = ct.c_size_t(_HEADER + capacity)
        _check(self.rt.comm_alloc_windows, self.handle, size, ct.byref(self.context))
        _check(self.rt.comm_get_local_window_base, self.handle, ct.byref(self.address))
        _check(self.acl.aclrtMemset, self.address, size, 0, ct.c_size_t(_HEADER))
        self.barrier()

    def share(self, name, obj):
        """Exchange host metadata outside the measured region."""
        paths = [self.root / f"{name}.{r}.json" for r in range(2)]
        paths[self.rank].write_text(json.dumps(obj, allow_nan=False))
        _barrier(self.group)
        result = [json.loads(path.read_text()) for path in paths]
        _barrier(self.group)
        return result

    def barrier(self):
        self.stream.synchronize()
        _barrier(self.group)

    def check(self):
        self.stream.synchronize()
        flags = (ct.c_uint32 * (_HEADER // 4))()
        size = ct.c_size_t(_HEADER)
        _check(self.acl.aclrtMemcpy, flags, size, self.address, size, 2)
        for i in range(self.workers):
            error = flags[i * 128 + 96]
            if error:
                raise RuntimeError(f"Peer timeout on rank {self.rank}, worker {i}, stage {error}")

    def close(self):
        self.barrier()
        _check(self.rt.comm_destroy, self.handle)
        self.handle = None

    def _transfer(self, x, op, group, shape, size):
        if not self.handle or torch.npu.current_stream(self.device) != self.stream:
            raise RuntimeError("The pair must own the current stream")
        if x.device != self.device or not x.is_contiguous() or x.requires_grad:
            raise ValueError("Expected contiguous inference data on the local device")
        if group not in (2, 8, 16) or not 0 < size or size % 32:
            raise ValueError("TP must be 2, 8 or 16 with a nonempty multiple of 32 bytes per slice")
        if size * (group - 1) > self.capacity or size * group >= 2**31:
            raise ValueError("Transfer exceeds the pair window or signed device offset range")
        if op == 1 and (x.dtype != torch.bfloat16 or size % 128):
            raise ValueError("ReduceScatter requires BF16 and a multiple of 64 elements per rank")
        y = x.new_empty(shape)
        tile = min(8192, max(128, ((size + 128 * self.workers - 1) // (128 * self.workers)) * 128))
        workers = min(self.workers, (size + tile - 1) // tile)
        self.lib.run_tp(_PTR(self.stream.npu_stream), _PTR(x.data_ptr()), _PTR(y.data_ptr()), self.context,
                        self.rank, op, group, size, tile, workers)
        return y

    def gather(self, x, group=16):
        return self._transfer(x, 0, group, (x.shape[0] * group, *x.shape[1:]), x.nbytes)

    def scatter(self, x, group=16):
        if group <= 0 or x.shape[0] % group:
            raise ValueError("ReduceScatter needs equal destination row blocks")
        return self._transfer(x, 1, group, (x.shape[0] // group, *x.shape[1:]), x.nbytes // group)

    def transpose(self, x, group=16):
        """Exchange already packed [group, local_rows, shard_width] blocks."""
        if x.ndim != 3 or x.shape[0] != group:
            raise ValueError("Expected one packed block per destination")
        return self._transfer(x, 2, group, (group * x.shape[1], x.shape[2]), x.nbytes // group)

    def exchange(self, x):
        """Send one payload to the physical peer and receive its matching payload."""
        return self._transfer(x, 3, 2, x.shape, x.nbytes)


def _child(rank, ids, shared, root, library, capacity, worker, args):
    pair = Pair(rank, ids[rank], shared, root, library, capacity)
    try:
        worker(pair, *args)
        pair.check()
        pair.close()
    except BaseException:
        shared.abort()
        raise


def run_pair(worker, *args, capacity=32 << 20, devices=None, library=None):
    """Run a picklable worker(pair, *args) on each of two assigned devices."""
    os.environ.setdefault("TASK_QUEUE_ENABLE", "0")
    assigned = os.getenv("TASK_DEVICE", "")
    devices = devices or assigned
    ids = [int(i) for i in devices.split(",") if i]
    if len(ids) != 2 or len(set(ids)) != 2 or min(ids) < 0:
        raise ValueError("Select two distinct devices via TASK_DEVICE or --device")
    if assigned and set(ids) != set(map(int, assigned.split(","))):
        raise ValueError("Devices must match the allocation")
    if library is None:
        root = Path(__file__).resolve().parents[3]
        library = Path(os.getenv("PYPTO_PROG_BUILD_DIR", root / "build_output")) / "Kimi/tp.so"
    if not Path(library).is_file():
        raise FileNotFoundError(f"Build models/Kimi/tp/build.sh first. Missing {library}")
    shared = torch.multiprocessing.get_context("spawn").Barrier(2)
    with tempfile.TemporaryDirectory(prefix="kimi-pair-") as temp:
        params = (ids, shared, temp, library, capacity, worker, args)
        torch.multiprocessing.spawn(_child, args=params, nprocs=2)
