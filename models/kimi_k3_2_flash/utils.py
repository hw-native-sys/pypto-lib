# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Raw CCE launch on the current Torch stream or from host validation buffers."""

import ctypes as ct
import os
from contextlib import ExitStack
from pathlib import Path

import torch

from models.kimi_k3_2_flash.config import LATENT


def call(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} returned {status}")


def core_pairs(acl, device, stream):
    acl.aclrtGetSocName.restype = ct.c_char_p
    name = acl.aclrtGetSocName()
    if not name or b"950" not in name:
        raise RuntimeError(f"Expected Ascend 950, got {name!r}")
    limits = []
    for resource, attribute in enumerate((102, 201)):  # Cube and Vector core counts.
        hardware, quota = ct.c_int64(), ct.c_uint32()
        call(acl.aclrtGetDeviceInfo, device, attribute, ct.byref(hardware))
        call(acl.aclrtGetStreamResLimit, stream, resource, ct.byref(quota))
        limits.append(min(hardware.value, quota.value))
    workers = min(32, limits[0], limits[1] // 2)
    if workers < 1:
        raise RuntimeError(f"Insufficient Cube/Vector stream quota {limits}")
    return workers


class Kernel:
    """Keep the library and all device buffers alive until stream completion."""

    def __init__(self, library: Path):
        self.acl = ct.CDLL("libascendcl.so", mode=ct.RTLD_GLOBAL)
        self.runtime = ct.CDLL("libruntime.so", mode=ct.RTLD_GLOBAL)
        self.library = ct.CDLL(str(library.resolve()))
        self.launch = self.library.run_mega
        self.launch.restype = None

    def run(self, tensors, floats, integers, *, host_device=None):
        scalars = [*(ct.c_float(v) for v in floats), *(ct.c_int64(v) for v in integers)]
        if host_device is not None:
            self._from_host(tensors, scalars, host_device)
            return
        device = tensors["x"].device
        if device.type != "npu":
            raise ValueError("Expected NPU tensors or an explicit validation device")
        if os.environ.get("TASK_QUEUE_ENABLE") != "0":
            raise RuntimeError("Set TASK_QUEUE_ENABLE=0 before importing Torch for raw NPU launches")
        with torch.npu.device(device):
            stream = ct.c_void_p(torch.npu.current_stream(device).npu_stream)
            workers = core_pairs(self.acl, device.index, stream)
            pointers = [ct.c_void_p(t.data_ptr()) for t in tensors.values()]
            self.launch(stream, *pointers, *scalars, workers)

    def _from_host(self, tensors, scalars, device):
        """Synchronous validation on a private stream in a CPU-only Torch process."""
        acl = self.acl
        with ExitStack() as stack:
            call(acl.aclInit, None)
            stack.callback(call, acl.aclFinalize)
            call(acl.aclrtSetDevice, device)
            stack.callback(call, acl.aclrtResetDevice, device)
            stream = ct.c_void_p()
            call(acl.aclrtCreateStream, ct.byref(stream))
            stack.callback(call, acl.aclrtDestroyStream, stream)
            workers = core_pairs(acl, device, stream)
            addresses = []
            copies = []
            for name, t in tensors.items():
                # Include inter-block gaps in strided PA views.
                span = (t.size(0) - 1) * t.stride(0) + t[0].numel()
                size = ct.c_size_t(span * t.element_size())
                address = ct.c_void_p()
                call(acl.aclrtMalloc, ct.byref(address), size, 0)
                stack.callback(call, acl.aclrtFree, address)
                addresses.append(address)
                host = ct.c_void_p(t.data_ptr())
                if name != "scratch":
                    call(acl.aclrtMemcpy, address, size, host, size, 1)
                if name == "scratch":
                    latent_size = tensors["x"].size(0) * LATENT * torch.bfloat16.itemsize
                    copies.append((host, ct.c_size_t(latent_size), address))
                elif name in ("out", "pool", "state", "u", "k", "d"):
                    copies.append((host, size, address))
            self.launch(stream, *addresses, *scalars, workers)
            call(acl.aclrtSynchronizeStream, stream)
            for host, size, address in copies:
                call(acl.aclrtMemcpy, host, size, address, size, 2)
