# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Launch the raw CCE kernels on a single Ascend 950 stream or the CANN PV model."""

import ctypes as ct
import os
import subprocess
from importlib.util import find_spec
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

from models.Kimi.config import DIM, HEADS, P, WIDTH

BF = torch.bfloat16


def check(tensor, shape, dtype, device):
    if (
        tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(
            f"Expected contiguous {dtype} {shape} on {device}, got {tensor.dtype} {tuple(tensor.shape)} on {tensor.device}"
        )


def _call(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} failed with status {status}")


def _core_pairs(limit, cube, vector):
    """Each mixed worker uses a Cube core and two Vector cores."""
    workers = min(limit, int(cube), int(vector) // 2)
    if workers < 1:
        raise RuntimeError(f"No mixed workers available ({cube} Cube, {vector} Vector)")
    return workers


def validation_library(stage, library):
    """Build this checkout unless the caller explicitly requests a saved binary."""
    if library is not None:
        return library
    root = Path(__file__).resolve().parents[2]
    build = Path(os.environ.get("PYPTO_PROG_BUILD_DIR") or root / "build_output").resolve()
    env = {**os.environ, "PYPTO_PROG_BUILD_DIR": str(build)}
    subprocess.run(["bash", str(Path(__file__).with_name("build.sh")), stage], env=env, check=True)
    return build / "Kimi" / (stage + ".so")


class Kernels:
    """The caller owns the tensors and keeps them live on the current stream."""

    def __init__(self, library: Path, device: int | None):
        self.index = 0 if device is None else device
        self.acl = None
        self.limit = 32
        if device is None:
            self.runtime = ct.CDLL("libruntime_cmodel.so", mode=ct.RTLD_GLOBAL)
            self.device = torch.device("cpu")
        elif find_spec("torch_npu") is None:
            # Device CI can use a CPU-only PyTorch wheel. Keep tensors on
            # the host and run the same CCE binary through CANN directly.
            self.runtime = ct.CDLL("libruntime.so", mode=ct.RTLD_GLOBAL)
            self.device = torch.device("cpu")
            self.acl = acl = ct.CDLL("libascendcl.so", mode=ct.RTLD_GLOBAL)
            _call(acl.aclInit, None)
            _call(acl.aclrtSetDevice, device)
            acl.aclrtGetSocName.restype = ct.c_char_p
            name = acl.aclrtGetSocName()
            cube, vector = ct.c_int64(), ct.c_int64()
            # ACL_DEV_ATTR_CUBE_CORE_NUM and ACL_DEV_ATTR_VECTOR_CORE_NUM.
            _call(acl.aclrtGetDeviceInfo, device, 102, ct.byref(cube))
            _call(acl.aclrtGetDeviceInfo, device, 201, ct.byref(vector))
            if not name or b"950" not in name:
                raise RuntimeError(f"Expected Ascend 950, got {name!r}")
            self.limit = _core_pairs(self.limit, cube.value, vector.value)
            print(
                f"CANN device {device} {name.decode()} with {cube.value} Cube and {vector.value} Vector cores"
            )
        else:
            import torch_npu  # noqa: F401

            if os.environ.get("TASK_QUEUE_ENABLE") != "0":
                raise RuntimeError(
                    "Set TASK_QUEUE_ENABLE=0 before starting Python to order raw and Torch launches"
                )
            self.device = torch.device("npu", device)
            torch.npu.set_device(self.device)
            props = torch.npu.get_device_properties(device)
            if "950" not in props.name:
                raise RuntimeError(f"Expected Ascend 950, got {props.name}")
            self.limit = _core_pairs(self.limit, props.cube_core_num, props.vector_core_num)
            self.runtime = ct.CDLL("libruntime.so", mode=ct.RTLD_GLOBAL)
        self.library = ct.CDLL(str(library.resolve()))

    def launch(self, name, tensors, *scalars):
        fn = getattr(self.library, "run_" + name)
        fn.restype = None
        if any(not t.is_contiguous() or t.device != self.device for t in tensors):
            raise ValueError("Kernel arguments must be contiguous and on the selected device")
        if self.device.type == "cpu":
            self._run_from_host(fn, tensors, scalars)
        else:
            current = torch.npu.current_stream(self.device)
            stream = ct.c_void_p(current.npu_stream)
            fn(stream, *(ct.c_void_p(t.data_ptr()) for t in tensors), *scalars, self.limit)

    def _run_from_host(self, fn, tensors, scalars):
        rt = self.runtime
        buffers = []
        stream = ct.c_void_p()
        _call(rt.rtSetDevice, self.index)
        try:
            _call(rt.rtStreamCreate, ct.byref(stream), 0)
            for tensor in tensors:
                address = ct.c_void_p()
                size = ct.c_uint64(tensor.nbytes)
                _call(rt.rtMalloc, ct.byref(address), size, 0, 0)
                buffers.append(address)
                _call(rt.rtMemcpy, address, size, ct.c_void_p(tensor.data_ptr()), size, 1)
            fn(stream, *buffers, *scalars, self.limit)
            _call(rt.rtStreamSynchronize, stream)
            for tensor, address in zip(tensors, buffers, strict=True):
                size = ct.c_uint64(tensor.nbytes)
                _call(rt.rtMemcpy, ct.c_void_p(tensor.data_ptr()), size, address, size, 2)
        finally:
            for address in buffers:
                _call(rt.rtFree, address)
            if stream:
                _call(rt.rtStreamDestroy, stream)
            _call(rt.rtDeviceReset, self.index)


class Weights(NamedTuple):
    qkv: torch.Tensor
    decay_a: torch.Tensor
    decay_b: torch.Tensor
    beta: torch.Tensor
    gate: torch.Tensor
    norm: torch.Tensor
    output: torch.Tensor
    conv: torch.Tensor
    log_a: torch.Tensor
    bias: torch.Tensor


def pack_weights(w: Weights):
    """Pack static BF16 output-major matrices in physical [K/16, N, 16] NZ order."""

    def nz(x):
        return x.reshape(x.size(0), -1, 16).transpose(0, 1).contiguous()

    return Weights(
        nz(w.qkv),
        nz(w.decay_a),
        nz(w.decay_b),
        nz(F.pad(w.beta, (0, 0, 0, 16 - HEADS))),
        nz(w.gate),
        w.norm,
        nz(w.output),
        w.conv.permute(1, 2, 0, 3).contiguous(),
        w.log_a,
        w.bias,
    )


def check_weights(w, device):
    check(w.qkv, (WIDTH // 16, 3 * P, 16), BF, device)
    check(w.decay_a, (WIDTH // 16, DIM, 16), BF, device)
    check(w.decay_b, (DIM // 16, P, 16), BF, device)
    check(w.beta, (WIDTH // 16, 16, 16), BF, device)
    check(w.gate, (WIDTH // 16, P, 16), BF, device)
    check(w.norm, (DIM,), torch.float32, device)
    check(w.output, (P // 16, WIDTH, 16), BF, device)
    check(w.conv, (3, HEADS, 4, DIM), BF, device)
    check(w.log_a, (HEADS,), torch.float32, device)
    check(w.bias, (HEADS, DIM), torch.float32, device)


def random_weights(sample):
    return Weights(
        sample(3 * P, WIDTH),
        sample(DIM, WIDTH),
        sample(P, DIM),
        sample(HEADS, WIDTH),
        sample(P, WIDTH),
        sample(DIM, dtype=torch.float32, scale=0.2),
        sample(WIDTH, P),
        sample(4, 3, HEADS, DIM),
        sample(HEADS, dtype=torch.float32, scale=0.1),
        sample(HEADS, DIM, dtype=torch.float32, scale=0.1),
    )
