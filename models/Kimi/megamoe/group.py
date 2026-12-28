# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi EP windows on the current stream of an existing single-host HCCL process group."""

import ctypes as ct
import os
from pathlib import Path

import torch
import torch.distributed as dist

from models.Kimi.tp.transport import _HEADER, _PTR, _check, _runtime


def _tp8_counts(rank, world):
    """Fold the seven remote TP8 shards onto the other physical endpoints."""
    def multiplicity(src, dst):
        if src == dst:
            return 1
        return sum((src + 1 + i % (world - 1)) % world == dst for i in range(7))

    return [multiplicity(rank, i) for i in range(world)], [multiplicity(i, rank) for i in range(world)]


class ExpertGroup:
    """One rank per device, in process group order. The caller uses the opening stream.

    Pass a unique rendezvous path visible to this group. The owning model is
    responsible for initializing HCCL and selecting each rank's device first.
    Opening and closing are collective. The caller retains its process group.
    """

    def __init__(self, rendezvous, group=None, *, capacity=64 << 20, overlap=False):
        if not dist.is_initialized() or dist.get_backend(group) != "hccl":
            raise RuntimeError("Initialize HCCL before opening the expert group")
        if os.environ.get("TASK_QUEUE_ENABLE") != "0":
            raise RuntimeError("Set TASK_QUEUE_ENABLE=0 before importing torch_npu")
        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        if self.world not in (2, 4, 8) or not 0 <= self.rank < self.world:
            raise ValueError("Expected a single-host 2, 4 or 8 rank expert group")
        self.device = torch.device("npu", torch.npu.current_device())
        self.stream = torch.npu.current_stream(self.device)
        # Only the external multi-stream comparison needs extra
        # communicators, streams and cross-stream events.
        self.shared_stream = torch.npu.Stream(device=self.device) if overlap else None
        self.router_stream = torch.npu.Stream(device=self.device) if overlap else None
        if overlap:
            self.start = torch.npu.Event()
            self.routed = torch.npu.Event()
            self.quantized = torch.npu.Event()
            self.done = torch.npu.Event()
            self.gathered = [torch.npu.Event() for _ in range(8)]
            self.projected = [torch.npu.Event() for _ in range(8)]
        props = torch.npu.get_device_properties(self.device)
        if "950" not in props.name:
            raise RuntimeError(f"Expected Ascend 950, got {props.name}")
        self.cubes = min(32, int(props.cube_core_num))
        self.vectors = min(64, int(props.vector_core_num))
        self.send, self.recv = _tp8_counts(self.rank, self.world)
        self.capacity = capacity
        spec = torch.tensor([self.cubes, self.vectors, capacity], dtype=torch.int64, device=self.device)
        specs = spec.new_empty(3 * self.world)
        dist.all_gather_into_tensor(specs, spec, group=self.group)
        sizes = specs.view(self.world, 3).cpu().tolist()
        if not 0 < capacity < 2**31 or any(size != capacity for _, _, size in sizes):
            raise ValueError("All ranks must reserve the same positive capacity below 2 GiB")
        self.workers = 2 * min(min(c, v // 2) for c, v, _ in sizes)
        if self.workers < 2:
            raise RuntimeError("Each rank needs a Cube with two Vector workers")
        self.rt = _runtime()
        self.acl = ct.CDLL("libascendcl.so")
        self.context = _PTR()
        self.address = _PTR()
        current = _PTR()
        _check(self.acl.aclrtGetCurrentContext, ct.byref(current))
        try:
            self.handle = _PTR(self.rt.comm_init(
                self.rank, self.world, _PTR(self.stream.npu_stream), os.fsencode(Path(rendezvous)),
            ))
        finally:
            _check(self.acl.aclrtSetCurrentContext, current)
        if not self.handle:
            raise RuntimeError("Could not create the expert peer windows")
        try:
            size = ct.c_size_t(_HEADER + capacity)
            _check(self.rt.comm_alloc_windows, self.handle, size, ct.byref(self.context))
            _check(self.rt.comm_get_local_window_base, self.handle, ct.byref(self.address))
            _check(self.acl.aclrtMemset, self.address, size, 0, ct.c_size_t(_HEADER))
            self.barrier()
        except BaseException:
            self.rt.comm_destroy(self.handle)
            self.handle = None
            raise

    def barrier(self):
        self.stream.synchronize()
        if self.shared_stream is not None:
            self.shared_stream.synchronize()
            self.router_stream.synchronize()
        dist.barrier(group=self.group)

    def check(self):
        """Check asynchronous peer protocol errors after a run, outside graph capture."""
        self.stream.synchronize()
        flags = (ct.c_uint32 * (_HEADER // 4))()
        size = ct.c_size_t(_HEADER)
        _check(self.acl.aclrtMemcpy, flags, size, self.address, size, 2)
        for index in range(64):
            status = flags[index * 128 + 96]
            if status == 3:
                raise RuntimeError("Logical expert ID outside the model router range")
            if status:
                raise RuntimeError(f"Rank {self.rank} peer rendezvous {index} timed out at stage {status}")

    def close(self):
        if self.handle:
            self.barrier()
            _check(self.rt.comm_destroy, self.handle)
            self.handle = None

    def _rows(self, x, group, dtype=torch.bfloat16):
        if not self.handle or torch.npu.current_stream(self.device) not in (self.stream, self.shared_stream):
            raise RuntimeError("The group must own the current stream")
        if group != 8 or x.ndim != 2 or x.device != self.device or x.dtype != dtype or x.requires_grad:
            raise ValueError(f"Expected a local {dtype} matrix and TP8")
        return x.size(0)

    def _gather_into(self, y, x, dtype):
        rows = self._rows(x, 8, dtype)
        if self.world == 8:
            dist.all_gather_into_tensor(y, x.contiguous(), group=self.group)
        else:
            splits = [rows * n for n in self.recv], [rows * n for n in self.send]
            dist.all_to_all_single(y, x.repeat(8, 1), *splits, group=self.group)

    def gather(self, x, group):
        rows = self._rows(x, group)
        y = x.new_empty(8 * rows, x.size(1))
        self._gather_into(y, x, torch.bfloat16)
        return y

    def gather_packet(self, x):
        """Use one collective for small matrices and their exponent bytes."""
        gathered = x.new_empty(8 * x.size(0), x.size(1))
        self._gather_into(gathered, x, torch.uint8)
        return gathered

    def gather_mx(self, data, scales, x, factors):
        """Transfer packed group-32 E4M3 values and E8M0 scales without casting."""
        self._gather_into(data.view(torch.uint8), x.view(torch.uint8), torch.uint8)
        self._gather_into(scales.view(torch.uint8).flatten(1), factors.view(torch.uint8).flatten(1), torch.uint8)

    def scatter(self, x, group, *, out=None):
        total = self._rows(x, group)
        if total % 8:
            raise ValueError("Expected eight equally sized TP8 shards")
        rows = total // 8
        if out is not None:
            if self._rows(out, group) != rows or out.size(1) != x.size(1) or not out.is_contiguous():
                raise ValueError("Invalid TP8 output slice")
        if self.world == 8:
            if out is None:
                out = x.new_empty(rows, x.size(1))
            dist.reduce_scatter_tensor(out, x.contiguous(), group=self.group)
            return out

        # Reverse the gather's split counts before summing the eight partials.
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        splits = [rows * n for n in self.send], [rows * n for n in self.recv]
        dist.all_to_all_single(y, x.contiguous(), *splits, group=self.group)
        result = y.view(8, rows, x.size(1)).float().sum(0).bfloat16()
        return result if out is None else out.copy_(result)
