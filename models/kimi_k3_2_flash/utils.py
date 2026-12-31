# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Packed projection inputs, CPU reference utilities and stream-aware CCE launches."""

import ctypes as ct
import os
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F

from models.kimi_k3_2_flash.config import DK, DV, HIDDEN, LATENT


BF = torch.bfloat16
FP = torch.float32
F8 = torch.float8_e4m3fn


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

    def run(self, tensors, floats, integers, *, host_device=None, symbol="run_mega", latent_rows=None):
        launch = getattr(self.library, symbol)
        launch.restype = None
        scalars = [*(ct.c_float(v) for v in floats), *(ct.c_int64(v) for v in integers)]
        if host_device is not None:
            self._from_host(launch, tensors, scalars, host_device, latent_rows or tensors["x"].size(0))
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
            launch(stream, *pointers, *scalars, workers)

    def _from_host(self, launch, tensors, scalars, device, latent_rows):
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
                    latent_size = latent_rows * LATENT * BF.itemsize
                    copies.append((host, ct.c_size_t(latent_size), address))
                elif name in ("out", "pool", "state", "u", "k", "d", "history", "final"):
                    copies.append((host, size, address))
            launch(stream, *addresses, *scalars, workers)
            call(acl.aclrtSynchronizeStream, stream)
            for host, size, address in copies:
                call(acl.aclrtMemcpy, host, size, address, size, 2)


def pack_nz(matrix):
    """Pack [N,K] into physical [K/C0, ceil(N/16)*16, C0] with 32-byte C0."""
    n, k = matrix.shape
    c0 = 32 // matrix.element_size()
    if n % 16:
        matrix = F.pad(matrix, (0, 0, 0, 16 - n % 16))
    return matrix.view(-1, k // c0, c0).transpose(0, 1).contiguous()


def quantize(x):
    """Round to BF16, then use OCP group-32 scale selection and saturating E4M3."""
    values = x.bfloat16().float().unflatten(-1, (-1, 32))
    maximum = values.abs().amax(-1)
    exponent = torch.frexp(maximum)[1]
    codes = (exponent + 118).clamp(0, 254).byte()
    codes[maximum == 0] = 0
    inverse = torch.where(codes > 0, torch.exp2(127 - codes.float()), 0.0)
    payload = (values * inverse.unsqueeze(-1)).clamp(-448, 448).to(F8)
    return payload.flatten(-2), codes


def unpack(payload, scales):
    return (payload.float().unflatten(-1, (-1, 32)) * torch.exp2(scales.float() - 127).unsqueeze(-1)).flatten(
        -2
    )


def projection_inputs(rows, heads, sample):
    """Generate unpacked activations and weights for the shared projection path."""
    width = heads * DV
    args = {}

    def mx(name, n, k):
        args[name], args[name + "s"] = quantize(sample(n, k))

    mx("x", rows, HIDDEN)
    mx("wc", LATENT, HIDDEN)
    args["gain"] = 1 + sample(LATENT, std=0.1)
    mx("wqk", width, LATENT)
    mx("wv", width, HIDDEN)
    args["wa"] = sample(DK, LATENT)
    args["wb"] = sample(heads * DK, DK)
    args["wbet"] = sample(heads, LATENT)
    mx("wg", width, LATENT)
    args["norm"] = sample(DV, dtype=FP, std=0.2)
    mx("wo", HIDDEN, width)
    args["filter"] = sample(4, 2 * width, dtype=FP)
    return args


def checked_tensor(name, value, dtype, shape, device, *, paged=False):
    """Require contiguous rows and allow a separate pitch only for paged state blocks."""
    layout = value.is_contiguous()
    if paged and value.ndim > 1 and value.size(0) > 0:
        layout = value[0].is_contiguous() and value.stride(0) >= value[0].numel()
    if value.device != device or value.dtype != dtype or value.shape != shape or not layout:
        raise ValueError(f"Invalid {name}, expected {dtype} {shape} on {device}")
    return value


def projection_tensors(args, scale, lower_bound, eps, host_device):
    """Validate and order the common prefix of both direct launch ABIs."""
    rows, heads = args["x"].size(0), args["a"].numel()
    width = heads * DV
    if not -5 <= lower_bound <= 0 or not torch.finfo(FP).tiny <= eps <= torch.finfo(FP).max:
        raise ValueError("Invalid decay lower bound or normalization epsilon")
    if not abs(scale) <= torch.finfo(FP).max:
        raise ValueError("Expected a finite FP32 query scale")
    device = args["x"].device
    if host_device is not None and device.type != "cpu":
        raise ValueError("Host validation requires CPU tensors")
    tensors = {}

    def bind(name, dtype, shape):
        tensors[name] = checked_tensor(name, args[name], dtype, shape, device)

    def mx(name, n, k):
        bind(name, F8, (k // 32, n, 32))
        bind(name + "s", torch.uint8, (n, k // 32))

    bind("x", F8, (rows, HIDDEN))
    bind("xs", torch.uint8, (rows, HIDDEN // 32))
    mx("wc", LATENT, HIDDEN)
    bind("gain", BF, (LATENT,))
    mx("wqk", width, LATENT)
    mx("wv", width, HIDDEN)
    bind("wa", BF, (LATENT // 16, DK, 16))
    bind("wb", BF, (DK // 16, heads * DK, 16))
    bind("wbet", BF, (LATENT // 16, max(16, heads), 16))
    mx("wg", width, LATENT)
    bind("norm", FP, (DV,))
    mx("wo", HIDDEN, width)
    bind("filter", FP, (4, 2 * width))
    return tensors
