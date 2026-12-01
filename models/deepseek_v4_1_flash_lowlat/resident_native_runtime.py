# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Rank-local storage and phase dispatch for the opt-in DSpark path."""

from dataclasses import dataclass
from math import prod
import os
from pathlib import Path
import time

import torch

from simpler.task_interface import CallConfig, ChipStorageTaskArgs, ChipTensor, ChipWorker, DataType
from simpler_setup.runtime_builder import RuntimeBuilder
from simpler_setup.torch_interop import torch_dtype_to_datatype


@dataclass(frozen=True)
class View:
    address: int
    shape: tuple[int, ...]
    dtype: DataType
    itemsize: int

    @property
    def nbytes(self):
        return prod(self.shape) * self.itemsize

    def chip_tensor(self):
        return ChipTensor.make(self.address, self.shape, self.dtype, child_memory=True)

    def at(self, slot):
        if len(self.shape) < 2 or not 0 <= slot < self.shape[0]:
            raise ValueError("Device tensor slot is out of range")
        return View(self.address + slot * (self.nbytes // self.shape[0]), self.shape[1:],
                    self.dtype, self.itemsize)


DTYPE = {
    "INT32": (DataType.INT32, 4), "INT64": (DataType.INT64, 8), "UINT8": (DataType.UINT8, 1),
    "FLOAT32": (DataType.FLOAT32, 4), "BFLOAT16": (DataType.BFLOAT16, 2),
    "FP8E4M3FN": (DataType.FP8E4M3FN, 1),
}


def enabled() -> bool:
    """The stock entry and its cache key remain separate."""
    return os.getenv("DSPARK_RESIDENT_NATIVE", "0") == "1"


def load_direct_resident(library):
    """Choose the direct host binding once, before allocating launch resources."""
    if os.getenv("DSPARK_RESIDENT_LEGACY_CTYPES") == "1":
        return None
    from .resident_native_abi import ABI_SCHEMA
    from .pypto_direct_resident import DirectResidentArtifact
    from .resident_pypto_driver import build_resident

    artifact = library if isinstance(library, DirectResidentArtifact) else build_resident()
    return artifact.load_host(ABI_SCHEMA)


class ResidentRank:
    def __init__(self, rank, device, world, capsule, rootinfo):
        runtime = RuntimeBuilder("a5")
        runtime._LIB_DIR = Path(capsule)
        self.chip = ChipWorker()
        self.rank = rank
        self.device = device
        self.world = world
        self.allocations = []
        self.chip.init(device, runtime.get_binaries("percounter"))
        self.comm = 0
        try:
            self.comm = self.chip.comm_init(rank, world, str(rootinfo))
        except BaseException:
            self.chip.finalize()
            raise
        self.windows = {}
        self.views = {}

    def __enter__(self):
        return self

    def __exit__(self, typ, value, traceback):
        if self.comm:
            self.chip.comm_destroy(self.comm)
        for address in reversed(self.allocations):
            self.chip.free(address)
        self.chip.finalize()

    def alloc(self, shape, dtype, itemsize):
        nbytes = prod(shape) * itemsize
        if nbytes <= 0:
            raise ValueError("Cannot allocate an empty resident view")
        address = self.chip.malloc(nbytes)
        self.allocations.append(address)
        return View(address, tuple(shape), dtype, itemsize)

    def copy_to(self, view, source):
        if not source.is_contiguous() or source.nbytes != view.nbytes:
            raise ValueError("Host input must be contiguous and match the resident view")
        self.chip.copy_to(view.address, source.data_ptr(), view.nbytes)

    def copy_from(self, view, target):
        if not target.is_contiguous() or target.nbytes != view.nbytes:
            raise ValueError("Host output must be contiguous and match the resident view")
        self.chip.copy_from(target.data_ptr(), view.address, view.nbytes)

    def upload(self, source):
        view = self.alloc(source.shape, torch_dtype_to_datatype(source.dtype), source.element_size())
        self.copy_to(view, source)
        return view

    def initialize(self, layout, inputs):
        windows = (*layout["windows"], *layout.get("native_windows", ()))
        sizes = [((entry["size"] + 63) // 64) * 64 for entry in windows]
        self.window_size = sum(sizes)
        self.context = self.chip.comm_alloc_windows(self.comm, self.window_size)
        self.window_base = self.chip.comm_get_local_window_base(self.comm)
        self.window_zero = torch.zeros(self.window_size, dtype=torch.uint8)
        if self.chip.comm_get_window_size(self.comm) < self.window_size:
            raise RuntimeError("Communication window is smaller than the stock graph needs")
        offset = 0
        for entry, size in zip(windows, sizes, strict=True):
            dtype, itemsize = DTYPE[entry["dtype"]]
            view = View(self.window_base + offset, tuple(entry["shape"]), dtype, itemsize)
            if view.nbytes != entry["size"]:
                raise ValueError(f"Unexpected size for {entry['name']}")
            self.windows[entry["name"]] = view
            offset += size
        for name in layout["tensors"]:
            self.views[name] = self.upload(inputs[name])
        self.persistent = {}
        for entry in layout["persistent"]:
            dtype, itemsize = DTYPE[entry["dtype"]]
            self.persistent[entry["name"]] = self.alloc(entry["shape"], dtype, itemsize)

    def reset_windows(self):
        self.chip.copy_to(self.window_base, self.window_zero.data_ptr(), self.window_size)

    def stock_arguments(self, layout, *, cycle=None, phase=None):
        args = ChipStorageTaskArgs()
        for name in layout["tensors"]:
            view = self.views[name]
            if cycle is not None and name == "acceptance_log":
                # The standalone one-cycle partition always writes row zero.
                slot = view.at(cycle)
                view = View(slot.address, (1, *slot.shape), slot.dtype, slot.itemsize)
            args.add_tensor(view.chip_tensor())
        for entry in layout["windows"]:
            args.add_tensor(self.windows[entry["name"]].chip_tensor())
        if phase is not None:
            for entry in layout["persistent"]:
                args.add_tensor(self.persistent[entry["name"]].chip_tensor())
        args.add_scalar(self.rank)
        for _ in layout["windows"]:
            args.add_scalar(self.context)
        if phase is not None:
            if layout.get("full_target") and len(phase) == 4:
                phase = (*phase, 0)
            for value in phase:
                args.add_scalar(int(value))
        return args

    def run(self, executable, args):
        begin = time.monotonic_ns()
        self.chip.run(executable, args, CallConfig())
        return begin, time.monotonic_ns()
