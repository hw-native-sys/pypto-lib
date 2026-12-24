# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""K3.1 expert kernels. All reads, writes and collectives share the pair stream."""

import ctypes as ct
import os
from pathlib import Path
from typing import NamedTuple

import torch


LATENT = 3584
LOCAL_EXPERTS = 28
TOP_K = 16
CHUNK = 400


class Mapping(NamedTuple):
    origin: torch.Tensor
    counts: torch.Tensor


def _ptr(x):
    return ct.c_void_p(x.data_ptr())


def _check(x, shape, dtype, device):
    if x.shape != shape or x.dtype != dtype or x.device != device or not x.is_contiguous() or x.requires_grad:
        raise ValueError(f"Expected contiguous {dtype} {shape} for inference on {device}")


class Experts:
    """Local or peer route owner with one resident EP32 shard per physical rank."""

    def __init__(self, pair, library=None):
        self.pair = pair
        self.device = pair.device
        if library is None:
            root = Path(__file__).resolve().parents[3]
            library = Path(os.getenv("PYPTO_PROG_BUILD_DIR", root / "build_output")) / "Kimi/megamoe.so"
        self.lib = ct.CDLL(str(library))
        for fn in (self.lib.run_routed, self.lib.run_situ):
            fn.restype = None

    def _stream(self):
        if not self.pair.handle or torch.npu.current_stream(self.device) != self.pair.stream:
            raise RuntimeError("Run expert kernels on the pair's ordered stream")
        return ct.c_void_p(self.pair.stream.npu_stream)

    def _grid(self, tokens):
        if not 1 <= tokens <= CHUNK:
            raise ValueError("Each EP call must have 1..400 source tokens")
        slots = tokens * TOP_K
        if slots * LATENT * 2 > self.pair.capacity:
            raise ValueError("The symmetric window cannot hold all BF16 return rows")
        workers = min(self.pair.cubes, self.pair.workers // 2)
        if workers < 1:
            raise ValueError("A mixed group needs one Cube and two Vector workers")
        return slots, workers

    def routed(self, x, ids, probability, weights, *, prefill=False):
        """One mixed launch, including activation quantization and both exchanges.

        Each source must supply the same number of tokens. Original logical
        IDs are in [0,896). The returned map contains the device row count in
        origin[-1] and a local-input or peer-input top-k position per live row.
        """
        t = x.size(0)
        slots, workers = self._grid(t)
        _check(x, (t, LATENT), torch.bfloat16, self.device)
        _check(ids, (t, TOP_K), torch.int32, self.device)
        _check(probability, (t, TOP_K), torch.float32, self.device)
        if len(weights) != 4:
            raise ValueError("Expected gate/up and down panels with their scales")
        for i, (n, k) in enumerate(((6144, LATENT), (LATENT, 3072))):
            _check(weights[2 * i], (LOCAL_EXPERTS, n // 128, k // 32, 128, 16), torch.uint8, self.device)
            _check(weights[2 * i + 1], (LOCAL_EXPERTS, n // 128, 8, k // 64, 16, 2), torch.uint8, self.device)
        # Allocate for all local plus all peer routes, including a one-sided
        # expert hot spot. The second GEMM reuses both first-GEMM operands.
        q = x.new_empty((t, LATENT), dtype=torch.uint8)
        qs = q.new_empty((t, LATENT // 32))
        expanded = q.new_empty((slots * 2, LATENT))
        scales = q.new_empty((slots * 2, LATENT // 32))
        origin = ids.new_empty((slots * 2 + 1,))
        hist = ids.new_empty((workers * 2, 64))
        counts = ids.new_empty((LOCAL_EXPERTS,), dtype=torch.int64)
        tmp = x.new_empty((slots * 2, 6144))
        out = torch.empty_like(x)
        tensors = (x, ids, probability, *weights, q, qs, expanded, scales, origin, hist, counts, tmp, out)
        self.lib.run_routed(self._stream(), self.pair.context, *map(_ptr, tensors),
                            self.pair.rank, t, workers, int(not prefill))
        return out, Mapping(origin, counts)

    def situ(self, x):
        rows = x.size(0)
        width = x.size(1) // 2
        if not 1 <= rows <= 25600 or width not in (768, 3072, 4224):
            raise ValueError("Expected a K3.1 shared, routed or dense SiTU shape")
        _check(x, (rows, 2 * width), torch.bfloat16, self.device)
        y = x.new_empty((rows, width))
        workers = min(self.pair.vectors, ((width + 255) // 256) * ((rows + 31) // 32))
        self.lib.run_situ(self._stream(), _ptr(x), _ptr(y), rows, width, workers)
        return y
