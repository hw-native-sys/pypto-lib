# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two-rank CCU and Vector transfers on a single ordered stream per rank."""

import ctypes as ct
import json
import os
import tempfile
from pathlib import Path

import torch

_HEADER = 64 * 4 * 128
_PTR = ct.c_void_p
_AG, _RS, _A2A, _EXCHANGE, _AR = range(5)
_RS_LIMIT = 4 << 20
_COPY_LIMIT = 8 << 20


def _channel_slices(size, weights):
    if not weights or size < 32 * len(weights):
        return None
    if len(weights) == 1:
        return size, size, 1
    remaining = sum(weights)
    offset = 0
    boundaries = []
    # Leave a nonempty, 32-byte aligned slice even for asymmetric links.
    for i, weight in enumerate(weights[:-1]):
        budget = size - offset
        share = budget * weight // remaining
        alignment = 4096 if share >= 4096 else 32
        block = max(32, share // alignment * alignment)
        block = min(block, budget - 32 * (len(weights) - 1 - i))
        offset += block
        boundaries.append(offset)
        remaining -= weight
    boundaries.append(size)
    return boundaries[0], boundaries[1], len(weights)


def _schedule(op, size, group, weights, workers):
    if op == _EXCHANGE:
        return "mapped", ()
    payload = (group - 1) * size
    threshold = _RS_LIMIT if op in (_RS, _AR) else _COPY_LIMIT
    if 1 < len(weights) <= workers and payload >= threshold:
        slices = _channel_slices(size, weights)
        if slices:
            return "aiv", slices
    if size > (256 << 20):
        return "mapped", ()
    tile = min(32768, size & -size)
    lanes = min(8, size // tile)
    while size % (lanes * tile):
        lanes -= 1
    if size // (lanes * tile) >= 8192:
        return "mapped", ()
    return "ccu", (tile, lanes)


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
        self.cp_rank = rank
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
        self.lib.send_blocks.restype = None
        self.lib.receive_blocks.restype = None
        self.root = Path(root)
        sizes = self.share("devices", [device, self.cubes, self.vectors, capacity])
        if sizes[0][-1] != sizes[1][-1] or not 0 < capacity <= 2**31 - 1:
            raise ValueError("Both ranks must reserve the same positive payload size below 2 GiB")
        self.capacity = capacity
        self.workers = min(row[2] for row in sizes)
        self.commit_workers = 2 * min(min(row[1], row[2] // 2) for row in sizes)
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
        self._open_channels()

    def _open_channels(self):
        # Keep the TP communicator independent of the Simpler window and any
        # process groups owned by the model or the external reference.
        info = ct.create_string_buffer(self.lib.tp_root_size())
        path = self.root / "tp_root"
        if self.rank == 0:
            _check(self.lib.tp_root, info)
            path.write_bytes(info.raw)
        _barrier(self.group)
        if self.rank == 1:
            info.raw = path.read_bytes()
        _barrier(self.group)
        if self.rank == 0:
            path.unlink()

        # The Decode consumer can read a full TP16 gather from this buffer.
        # Its own block adds at most 1/15 to the receive window size.
        storage = ((self.capacity + (self.capacity + 14) // 15 + 511) // 512) * 512
        self.incoming = torch.empty(storage, device=self.device, dtype=torch.uint8)
        self.links = torch.empty((3, 2), device=self.device, dtype=torch.int64)
        self.domain = _PTR()
        table = _PTR(self.links.data_ptr())
        weights = (ct.c_uint32 * 3)()
        current = _PTR()
        _check(self.acl.aclrtGetCurrentContext, ct.byref(current))
        try:
            _check(self.lib.tp_open, ct.byref(self.domain), info, self.rank, _PTR(self.stream.npu_stream),
                   _PTR(self.incoming.data_ptr()), ct.c_uint64(storage), table, weights)
        finally:
            _check(self.acl.aclrtSetCurrentContext, current)
        self.weights = tuple(w for w in weights if w)
        peers = self.share("bandwidth", self.weights)
        if peers[0] != peers[1]:
            raise RuntimeError(f"Ranks disagree on UB_CTP channel weights {peers}")
        print(f"Rank {self.rank} UB_CTP channel weights {self.weights}", flush=True)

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
            if error == 3:
                raise RuntimeError(f"UB_CTP write or completion failed on rank {self.rank}, worker {i}")
            if error:
                raise RuntimeError(f"Peer timeout on rank {self.rank}, worker {i}, stage {error}")

    def close(self):
        self.barrier()
        _check(self.lib.tp_close, self.domain)
        self.domain = None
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
        if op in (_RS, _AR) and (x.dtype != torch.bfloat16 or size % 128):
            raise ValueError("Reduction requires BF16 and a multiple of 64 elements per rank")
        y = x.new_empty(shape)
        tile = min(8192, max(128, ((size + 128 * self.workers - 1) // (128 * self.workers)) * 128))
        workers = min(self.workers, (size + tile - 1) // tile)
        stream = _PTR(self.stream.npu_stream)
        src, dst = _PTR(x.data_ptr()), _PTR(y.data_ptr())
        incoming = _PTR(self.incoming.data_ptr())
        route, params = _schedule(op, size, group, self.weights, self.workers)
        if route == "mapped":
            self.lib.run_tp(stream, src, dst, self.context, self.rank, op, group, size, tile, workers)
            return y
        if route == "ccu":
            target = incoming if op in (_RS, _AR) else dst
            _check(self.lib.tp_ccu, self.domain, src, target, self.rank, op, group, ct.c_uint64(size),
                   ct.c_uint64(params[0]), ct.c_uint64(params[1]))
            if op not in (_RS, _AR):
                return y
        else:
            table = _PTR(self.links.data_ptr())
            self.lib.send_blocks(stream, table, self.context, src, self.rank, op, group, size, *params)
        self.lib.receive_blocks(stream, src, dst, incoming, self.rank, op, group, size, tile, workers)
        return y

    def borrow_gather(self, x, group):
        """Borrow the registered receive buffer through the next ordered consumer.

        Only a fused producer can use this storage. The next collective on
        this pair may overwrite it. Only TP16 Decode borrows this storage.
        """
        if group != 16 or x.nbytes * (group - 1) > self.capacity or x.nbytes * group >= 2**31:
            raise ValueError("The pair must reserve enough space for a TP16 gather")
        if not self.handle or torch.npu.current_stream(self.device) != self.stream:
            raise RuntimeError("The pair must own the current stream")
        if not x.ndim or not x.is_contiguous() or x.device != self.device or x.requires_grad or x.nbytes % 32:
            raise ValueError("Expected aligned, contiguous inference data on the local device")
        channels = self.weights[:self.commit_workers - 1]
        slices = _channel_slices(x.nbytes, channels)
        if not slices:
            raise ValueError("Input rows are too short for the registered channels")
        storage = self.incoming[:x.nbytes * group].view(x.dtype)
        return storage.view(x.shape[0] * group, *x.shape[1:]), self.links, self.context, self.rank, slices

    def gather(self, x, group=16):
        return self._transfer(x, _AG, group, (x.shape[0] * group, *x.shape[1:]), x.nbytes)

    def scatter(self, x, group=16):
        if group <= 0 or x.shape[0] % group:
            raise ValueError("ReduceScatter needs equal destination row blocks")
        return self._transfer(x, _RS, group, (x.shape[0] // group, *x.shape[1:]), x.nbytes // group)

    def transpose(self, x, group=16):
        """Exchange already packed [group, local_rows, shard_width] blocks."""
        if x.ndim != 3 or x.shape[0] != group:
            raise ValueError("Expected one packed block per destination")
        return self._transfer(x, _A2A, group, (group * x.shape[1], x.shape[2]), x.nbytes // group)

    def all_reduce(self, x):
        """Sum two physical ranks and return the complete result on both."""
        return self._transfer(x, _AR, 2, x.shape, x.nbytes)

    def exchange(self, x):
        """Send one payload to the physical peer and receive its matching payload."""
        return self._transfer(x, _EXCHANGE, 2, x.shape, x.nbytes)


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
