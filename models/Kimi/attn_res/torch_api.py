# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Stream-ordered Kimi AttnRes for Torch NPU eager execution and graph capture."""

import ctypes as ct
import math
import os
from pathlib import Path
from typing import NamedTuple

import torch

from .config import HIDDEN_SIZE as D, HISTORY_CAPACITY, RMS_NORM_EPS, SLOTS_PER_BLOCK


class _Args(ct.Structure):
    """DirectArgs in arguments.h. A kernel launch copies this payload into the graph."""

    _fields_ = [
        ("fields", ct.c_uint64 * 9), ("rows", ct.c_uint32), ("slots", ct.c_uint32), ("capacity", ct.c_uint32),
    ]


class _Block(NamedTuple):
    queries: torch.Tensor
    gammas: torch.Tensor
    valid: int
    next_slot: int


def _epsilon(x):
    value = ct.c_float(x)
    if not math.isfinite(value.value) or value.value <= 0:
        raise ValueError("Expected a finite positive FP32 epsilon")
    return ct.c_uint32.from_buffer(value).value


def _library(path):
    if path is None:
        root = Path(__file__).resolve().parents[3]
        path = Path(os.getenv("PYPTO_PROG_BUILD_DIR", root / "build_output")) / "Kimi/attn_res.so"
    lib = ct.CDLL(str(path))
    signature = [ct.c_void_p, ct.c_int, ct.POINTER(_Args)]
    for fn in (lib.run_prepare, lib.run_update, lib.run_end, lib.run_history, lib.run_output):
        fn.restype = None
        fn.argtypes = signature + ([ct.c_bool] if fn in (lib.run_update, lib.run_end) else [])
    return lib


class AttnRes:
    """One rank's scratch space, bound to the current Torch NPU stream.

    Construct outside capture. Keep the instance, history and captured inputs
    alive through all replays. Use a separate instance per concurrent stream.
    """

    def __init__(self, history, *, score_eps=RMS_NORM_EPS, norm_eps=RMS_NORM_EPS, library=None):
        if os.getenv("TASK_QUEUE_ENABLE") != "0":
            raise RuntimeError("Set TASK_QUEUE_ENABLE=0 before importing torch_npu")
        if history.device.type != "npu" or history.ndim != 3 or not 1 <= history.size(0) <= 3200:
            raise ValueError("Expected A5 history with 1..3200 local token rows")
        self.device = history.device
        self.rows = history.size(0)
        self._check(history, (self.rows, HISTORY_CAPACITY, D), torch.float32)
        self.stream = torch.npu.current_stream(self.device)
        self._check_stream()
        props = torch.npu.get_device_properties(self.device.index)
        if "950" not in props.name or props.vector_core_num < 1:
            raise RuntimeError("Expected an Ascend 950 with available Vector cores")
        self._vectors = min(64, int(props.vector_core_num))
        self._score = _epsilon(score_eps)
        self._norm = _epsilon(norm_eps)
        self._lib = _library(library)
        self.history = history
        self.partial = history.new_empty((self.rows, D))
        self._prepared = history.new_empty((SLOTS_PER_BLOCK, self.rows, D + 2))
        self._block = None

    def _check_stream(self):
        if torch.npu.current_device() != self.device.index or torch.npu.current_stream(self.device) != self.stream:
            raise RuntimeError("Use the device and stream that own this AttnRes workspace")

    def _check(self, x, shape, dtype=torch.bfloat16):
        if x.device != self.device or x.shape != shape or x.dtype != dtype or x.requires_grad or not x.is_contiguous():
            raise ValueError(f"Expected contiguous {dtype} inference data of shape {shape} on {self.device}")

    def _launch(self, fn, tensors, scalars=(), *, slots=1, flag=None):
        self._check_stream()
        words = [x.data_ptr() for x in tensors]
        args = _Args((*words, *scalars), self.rows, slots, HISTORY_CAPACITY)
        workers = min(self._vectors, self.rows * slots)
        extra = () if flag is None else (flag,)
        fn(self.stream.npu_stream, workers, ct.byref(args), *extra)

    def append_history(self, entry, index=0):
        """Widen a local BF16 embedding or carry into one history column."""
        if self._block is not None or type(index) is not int or not 0 <= index < HISTORY_CAPACITY:
            raise ValueError("Write a valid history column between blocks")
        self._check(entry, (self.rows, D))
        self._launch(self._lib.run_history, (entry, self.history), (index,))

    def prepare(self, queries, gammas, valid_blocks):
        """Return the first normalized input. Bind all receiving weights for this block."""
        if self._block is not None:
            raise RuntimeError("Finish the current block before preparing the next one")
        if queries.ndim != 2:
            raise ValueError("Expected queries of shape [slots, 7168]")
        slots = queries.size(0)
        if not 1 <= slots <= SLOTS_PER_BLOCK:
            raise ValueError("Expected 1..24 slots")
        if type(valid_blocks) is not int or not 1 <= valid_blocks <= HISTORY_CAPACITY:
            raise ValueError("Expected 1..8 valid history columns")
        self._check(queries, (slots, D), torch.float32)
        self._check(gammas, (slots, D))
        y = gammas.new_empty((self.rows, D))
        self._launch(self._lib.run_prepare, (self.history, queries, gammas[0], self._prepared, y),
                     (valid_blocks, self._score, self._norm), slots=slots)
        if slots == 1:
            self.partial.zero_()
        self._block = _Block(queries, gammas, valid_blocks, 1)
        return y

    def update(self, delta, slot):
        """Consume the previous sublayer's BF16 delta and return normalized input for slot."""
        if self._block is None:
            raise RuntimeError("Prepare a block before Update")
        queries, gammas, valid, expected = self._block
        if type(slot) is not int or slot != expected or slot >= len(queries):
            raise ValueError("Consume slots in order and pass the last delta to end")
        self._check(delta, (self.rows, D))
        y = torch.empty_like(delta)
        self._launch(self._lib.run_update, (delta, queries[slot], self._prepared[slot], gammas[slot], self.partial, y),
                     (self._score, self._norm), flag=slot == 1)
        self._block = _Block(queries, gammas, valid, slot + 1)
        return y

    def end(self, delta, *, append=False):
        """Add the final delta. Append the rounded exit in place or return the BF16 carry."""
        if self._block is None or self._block.next_slot != len(self._block.queries):
            raise RuntimeError("End requires all normalized inputs for the current block")
        valid = self._block.valid
        if append and valid == HISTORY_CAPACITY:
            raise ValueError("History is full. Return a carry for Output AttnRes.")
        self._check(delta, (self.rows, D))
        dst = self.history if append else torch.empty_like(delta)
        self._launch(self._lib.run_end, (delta, self.partial, dst), (valid,), flag=append)
        self._block = None
        return dst

    def output(self, carry, query, gamma, valid_blocks=HISTORY_CAPACITY):
        """Score the history and final exit once. Return the mixture and normalized output."""
        if self._block is not None or type(valid_blocks) is not int or not 0 <= valid_blocks <= HISTORY_CAPACITY:
            raise ValueError("Finish the block and provide 0..8 valid history columns")
        self._check(carry, (self.rows, D))
        self._check(query, (D,), torch.float32)
        self._check(gamma, (D,))
        mixture = torch.empty_like(carry)
        output = torch.empty_like(carry)
        self._launch(self._lib.run_output, (self.history, carry, query, gamma, mixture, output),
                     (valid_blocks, self._score, self._norm))
        return mixture, output
