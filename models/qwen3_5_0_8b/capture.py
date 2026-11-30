# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Synchronous native Kernel execution and retained HBG replay for the PyPTO forward."""
import ctypes
from dataclasses import dataclass
from pathlib import Path

import simpler_setup
import torch
import torch_npu  # noqa: F401 - registers the NPU torch device
from pypto.runtime._execution_mode import claim_kernel_mode

try:
    from models.qwen3_5_0_8b.native import _qwen_capture
except ImportError as error:
    raise ImportError("Build the replay adapter with python -m models.qwen3_5_0_8b.native.build") from error


# Keep borrowed pointers alive when the driver cannot confirm stream teardown.
_pending_close = set()


@dataclass
class Resident:
    tensor: torch.Tensor

    @property
    def shape(self):
        return tuple(self.tensor.shape)

    @property
    def dtype(self):
        return self.tensor.dtype

    @property
    def nbytes(self):
        return self.tensor.nbytes

    @property
    def data_ptr(self):
        return self.tensor.data_ptr()


class CaptureWorker:
    available_dtypes = {torch.float32: 0, torch.int32: 2, torch.bfloat16: 6}

    def __init__(self, device):
        claim_kernel_mode()
        self.device = torch.device(f"npu:{device}")
        torch.npu.set_device(self.device)
        torch.empty(1, device=self.device)
        assets = Path(simpler_setup.__file__).resolve().parent / "_assets/build/lib/a2a3"
        self.session = _qwen_capture.Session(device, str(assets))
        self.acl = ctypes.CDLL("libascendcl.so")
        self.acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                        ctypes.c_size_t, ctypes.c_int]
        self.staging = {}
        self.recorded = {}
        self.resident = []
        self.closed = False

    def alloc_tensor(self, shape, dtype, *, init):
        value = Resident(init.to(self.device))
        self.resident.append(value)
        return value

    def copy_from(self, destination, source, nbytes):
        if self.acl.aclrtMemcpy(destination, nbytes, source, nbytes, 2):
            raise RuntimeError("Failed to snapshot the PyPTO device cache")

    def copy_to(self, destination, source, nbytes):
        if self.acl.aclrtMemcpy(destination, nbytes, source, nbytes, 1):
            raise RuntimeError("Failed to restore the PyPTO device cache")

    def register(self, compiled):
        binary = compiled.chip_callable
        cid = self.session.reg(int(binary.buffer_ptr()), int(binary.buffer_size()))
        host_indices = set(compiled.runtime_config.get("host_tensor_indices", ()))

        def dispatch(*args, graph_slot=-1, result=None):
            # Call-site scalars shape the compiled host graph. HOST tensor values
            # are consumed during preparation. DEVICE tensor contents can change on replay.
            torch.npu.set_device(self.device)
            host_bindings = []
            shapes = []
            scalars = []
            tensors = []
            for arg in args:
                if isinstance(arg, int):
                    scalars.append(arg)
                else:
                    index = len(tensors)
                    tensors.append(arg)
                    shapes.append((arg.shape, arg.dtype))
                    if index in host_indices:
                        host_bindings.append(tuple(arg.flatten().tolist()))
            key = (cid, scalars, shapes, host_bindings)
            capture = graph_slot >= 0
            record = capture and key != self.recorded.get(graph_slot)
            if record and graph_slot in self.recorded:
                self.session.discard(graph_slot)
                del self.recorded[graph_slot]

            bindings = []
            copyback = None
            for index, arg in enumerate(tensors):
                host = index in host_indices
                if isinstance(arg, Resident):
                    buf = arg.tensor
                elif host:
                    buf = arg
                else:
                    slot = (cid, graph_slot, index)
                    buf = self.staging.get(slot)
                    if buf is None or buf.shape != arg.shape or buf.dtype != arg.dtype:
                        buf = torch.empty_like(arg, device=self.device)
                        self.staging[slot] = buf
                    if arg is result:
                        copyback = (arg, buf)
                    elif index < len(tensors) - 2:
                        buf.copy_(arg)
                bindings.append((buf.data_ptr(), tuple(buf.shape), self.available_dtypes[buf.dtype], host))
            torch.npu.synchronize(self.device)
            if record or not capture:
                self.session.submit(cid, bindings, scalars, graph_slot)
            if capture:
                self.recorded[graph_slot] = key
                self.session.replay(graph_slot)
            if copyback is not None:
                destination, source = copyback
                destination.copy_(source)

        return dispatch

    def close(self):
        if not self.closed:
            try:
                self.session.close()
            except BaseException:
                _pending_close.add(self)
                raise
            _pending_close.discard(self)
            self.staging.clear()
            self.resident.clear()
            self.closed = True
