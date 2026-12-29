# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""K3.1 expert kernels on the ordered stream that owns the EP windows."""

import ctypes as ct
import os
from pathlib import Path
from typing import NamedTuple

import torch


LATENT = 3584
LOCAL_EXPERTS = 28
TOP_K = 16
CHUNK = 400
MAX_BLOCK = 464
INPUT_WIDTH = 7168
INPUT_PACKET = INPUT_WIDTH + INPUT_WIDTH // 32


class Mapping(NamedTuple):
    origin: torch.Tensor
    counts: torch.Tensor


def _ptr(x):
    return ct.c_void_p(x.data_ptr())


def _check(x, shape, dtype, device):
    if x.shape != shape or x.dtype != dtype or x.device != device or not x.is_contiguous() or x.requires_grad:
        raise ValueError(f"Expected contiguous {dtype} {shape} for inference on {device}")


def projection_ptrs(projections, shapes, device):
    """Validate packed projections and return data and scale pointers in launch order."""
    args = []
    for (data, scale), (k, n) in zip(projections, shapes, strict=True):
        if scale is None:
            _check(data, (n // 128, k // 16, 128, 16), torch.bfloat16, device)
            args.extend((_ptr(data), None))
        else:
            _check(data, (n // 128, k // 32, 128, 32), torch.uint8, device)
            _check(scale, (n // 128, 8, k // 64, 16, 2), torch.uint8, device)
            args.extend((_ptr(data), _ptr(scale)))
    return args


def window_bytes(tokens, world):
    """The dispatch descriptors, MX packets and overlaid TP/EP responses."""
    packet = (LATENT + LATENT // 32 + 31) & ~31
    dispatch = (world - 1) * tokens * (TOP_K * 4 + packet)
    return ((dispatch + 511) & ~511) + tokens * TOP_K * LATENT * 2


def block_rows(rows, world, capacity):
    """Return the largest block for this prompt and the available peer window."""
    if rows <= CHUNK:
        return rows
    if world == 8:
        # Share the tail across all blocks. More than two large blocks
        # tend to split hot experts across extra 288-row weight tiles.
        bound = MAX_BLOCK if rows <= 2 * MAX_BLOCK else 432
        blocks = (rows + bound - 1) // bound
        stride = (rows + blocks - 1) // blocks
        if window_bytes(stride, world) > capacity:
            blocks = (rows + CHUNK - 1) // CHUNK
            stride = (rows + blocks - 1) // blocks
        return stride
    last = CHUNK + rows % CHUNK
    if last <= MAX_BLOCK and window_bytes(last, world) <= capacity:
        return last
    return CHUNK


class Experts:
    """Local or peer route owner with one resident EP32 shard per physical rank."""

    def __init__(self, pair, library=None):
        self.pair = pair
        self.device = pair.device
        self.world = getattr(pair, "world", 2)
        if self.world not in (2, 4, 8) or not 0 <= pair.rank < self.world:
            raise ValueError("Expected a two, four or eight rank group")
        if library is None:
            root = Path(__file__).resolve().parents[3]
            filename = "megamoe.so" if self.world == 2 else f"megamoe_ep{self.world}.so"
            library = Path(os.getenv("PYPTO_PROG_BUILD_DIR", root / "build_output")) / "Kimi" / filename
        self.lib = ct.CDLL(str(library))
        if self.lib.moe_arity() != self.world:
            raise ValueError("Wrong EP group size")
        for fn in (self.lib.run_routed, self.lib.run_situ, self.lib.run_megamoe):
            fn.restype = None

    def _stream(self):
        if not self.pair.handle or torch.npu.current_stream(self.device) != self.pair.stream:
            raise RuntimeError("Run expert kernels on the group's ordered stream")
        return ct.c_void_p(self.pair.stream.npu_stream)

    def _grid(self, tokens, limit=CHUNK):
        if not 1 <= tokens <= limit:
            raise ValueError(f"Each EP call must have 1..{limit} source tokens")
        slots = tokens * TOP_K
        # Return slots follow dispatch packets at a 512-byte boundary.
        # Both are live until their last reader finishes this launch.
        if window_bytes(tokens, self.world) > self.pair.capacity:
            raise ValueError("The symmetric window cannot hold the dispatch and return rows")
        vector_limit = getattr(self.pair, "commit_workers", self.pair.workers)
        workers = min(self.pair.cubes, vector_limit // 2)
        if workers < 1:
            raise ValueError("A mixed group needs one Cube and two Vector workers")
        return slots, workers

    def _check_experts(self, weights):
        if len(weights) != 4:
            raise ValueError("Expected gate/up and down panels with their scales")
        for i, (n, k) in enumerate(((6144, LATENT), (LATENT, 3072))):
            _check(weights[2 * i], (LOCAL_EXPERTS, n // 128, k // 32, 128, 16), torch.uint8, self.device)
            _check(weights[2 * i + 1], (LOCAL_EXPERTS, n // 128, 8, k // 64, 16, 2), torch.uint8, self.device)

    def mixed(self, x, ids, probability, projections, experts, gamma, prefill, eps, *, router=None):
        """With a router, write the selected IDs and probabilities. Otherwise consume them."""
        stream = self._stream()
        rows = x.size(0)
        if not 1 <= rows <= 3200 or not 0 < eps < float("inf"):
            raise ValueError("Expected 1..3200 local rows and a finite positive RMSNorm epsilon")
        _check(x, (rows, INPUT_WIDTH), torch.bfloat16, self.device)
        _check(ids, (rows, TOP_K), torch.int32, self.device)
        _check(probability, (rows, TOP_K), torch.float32, self.device)
        _check(gamma, (LATENT,), torch.bfloat16, self.device)
        gate = bias = None
        if router is not None:
            weight, correction = router
            _check(weight, (32 * LOCAL_EXPERTS, INPUT_WIDTH), torch.bfloat16, self.device)
            _check(correction, (32 * LOCAL_EXPERTS,), torch.float32, self.device)
            gate, bias = _ptr(weight), _ptr(correction)
        self._check_experts(experts)
        shapes = ((INPUT_WIDTH, LATENT), (LATENT, INPUT_WIDTH), (INPUT_WIDTH, 1536), (768, INPUT_WIDTH))
        dense = projection_ptrs(projections, shapes, self.device)
        if any(scale is None for scale in dense[1::2]):
            raise ValueError("K3.1 MegaMoE requires four MXFP8 projections")

        # Reuse one chunk's scratch across the entire prompt. Size the
        # expert buffers for all physical sources choosing this rank.
        t = block_rows(rows, self.world, self.pair.capacity)
        slots, cores = self._grid(t, MAX_BLOCK)
        limit = slots * self.world
        out = torch.empty_like(x)
        shared = x.new_empty((8 * t, INPUT_WIDTH))
        latent = x.new_empty((t, LATENT))
        expanded = x.new_empty((limit, LATENT), dtype=torch.uint8)
        factors = x.new_empty((limit, LATENT // 32), dtype=torch.uint8)
        origin = ids.new_empty((limit + 1,))
        hist = ids.new_empty((cores * 2, 64))
        counts = ids.new_empty((LOCAL_EXPERTS,), dtype=torch.int64)
        # Gate/Up stays in UB on the overlapping path. Short tails still use the full layout.
        intermediate = x.new_empty((self.lib.megamoe_workspace(rows, cores, t),))
        tensors = (*experts, gamma, shared, latent, expanded, factors, origin, hist, counts, intermediate, out)
        self.lib.run_megamoe(
            stream, self.pair.context, _ptr(x), _ptr(ids), _ptr(probability), *dense, *map(_ptr, tensors),
            self.pair.rank, rows, cores,
            int(not prefill), ct.c_float(eps), gate, bias, t,
        )
        return out

    def routed(self, x, ids, probability, weights, *, prefill=False):
        """One mixed launch, including activation quantization and both exchanges.

        Each source must supply the same number of tokens. Original logical
        IDs are in [0,896). The returned map contains the device row count in
        origin[-1] and a source top-k position per live row.
        For position p the source is (rank + p // (16 * t)) % world.
        The source token and slot are divmod(p % (16 * t), 16).
        """
        return self._routed_into(x, ids, probability, weights, prefill, torch.empty_like(x))

    def _routed_into(self, x, ids, probability, weights, prefill, out):
        t = x.size(0)
        slots, workers = self._grid(t)
        _check(x, (t, LATENT), torch.bfloat16, self.device)
        _check(ids, (t, TOP_K), torch.int32, self.device)
        _check(probability, (t, TOP_K), torch.float32, self.device)
        self._check_experts(weights)
        # Allocate for all local plus all peer routes, including a one-sided
        # expert hot spot. The second GEMM reuses both first-GEMM operands.
        # The mixed grid consumes local dispatch data before GMM1
        # starts. Reuse the first bytes of its output until that barrier.
        tmp = x.new_empty((self.lib.megamoe_workspace(t, workers, t),))
        dispatch = tmp.view(torch.uint8).view(-1)
        q = dispatch[:t * LATENT]
        qs = dispatch[t * LATENT:t * (LATENT + LATENT // 32)]
        expanded = x.new_empty((slots * self.world, LATENT), dtype=torch.uint8)
        scales = x.new_empty((slots * self.world, LATENT // 32), dtype=torch.uint8)
        origin = ids.new_empty((slots * self.world + 1,))
        hist = ids.new_empty((workers * 2, 64))
        counts = ids.new_empty((LOCAL_EXPERTS,), dtype=torch.int64)
        _check(out, (t, LATENT), torch.bfloat16, self.device)
        tensors = (x, ids, probability, *weights, q, qs, expanded, scales, origin, hist, counts, tmp, out)
        self.lib.run_routed(self._stream(), self.pair.context, *map(_ptr, tensors),
                            self.pair.rank, t, workers, int(not prefill))
        return out, Mapping(origin, counts)

    def pack_input(self, x):
        """Make a rank-local MX packet and zero-copy views of both operands."""
        rows = x.size(0)
        if not 1 <= rows <= 64:
            raise ValueError("Expected one to 64 local rows for a packed gather")
        _check(x, (rows, INPUT_WIDTH), torch.bfloat16, self.device)
        packet = x.new_empty((rows * INPUT_PACKET,), dtype=torch.uint8)
        workers = min(self.pair.vectors, rows * (INPUT_WIDTH // 1024))
        launch = self.lib.run_mx_packet
        launch.restype = None
        launch(self._stream(), _ptr(x), _ptr(packet), rows, workers)
        split = rows * INPUT_WIDTH
        data = packet[:split].view(torch.float8_e4m3fn).view(rows, INPUT_WIDTH)
        factors = packet[split:].view(rows, INPUT_WIDTH // 64, 2)
        return packet.view(rows, INPUT_PACKET), data, factors

    def unpack_input(self, packets, data, scales):
        """Unpack a TP8 AllGather on the shared stream."""
        rows = packets.size(0) // 8
        if not 1 <= rows <= 64:
            raise ValueError("Expected one to 64 local rows for a packed gather")
        _check(packets, (8 * rows, INPUT_PACKET), torch.uint8, self.device)
        _check(data, (8 * rows, INPUT_WIDTH), torch.float8_e4m3fn, self.device)
        _check(scales, (8 * rows, INPUT_WIDTH // 64, 2), torch.uint8, self.device)
        stream = torch.npu.current_stream(self.device)
        if not self.pair.handle or stream != getattr(self.pair, "shared_stream", None):
            raise RuntimeError("Unpack inputs on the shared TP stream")
        launch = self.lib.run_mx_unpack
        launch.restype = None
        launch(ct.c_void_p(stream.npu_stream), _ptr(packets), _ptr(data), _ptr(scales),
               rows, min(self.pair.vectors, rows * 8))

    def shared_situ_mx(self, x):
        """Compute shared SiTU and its group-32 MX input for the down projection."""
        rows = x.size(0)
        if not 1 <= rows <= 25600 or rows % 8:
            raise ValueError("Expected an entire TP8 block of shared activation rows")
        _check(x, (rows, 1536), torch.bfloat16, self.device)
        data = x.new_empty((rows, 768), dtype=torch.float8_e4m3fn)
        scales = x.new_empty((rows, 12, 2), dtype=torch.uint8)
        grain = 1 if rows <= 512 else 4
        workers = min(self.pair.vectors, rows // grain)
        launch = self.lib.run_situ_mx
        launch.restype = None
        launch(self._stream(), _ptr(x), _ptr(data), _ptr(scales), rows, workers, grain)
        return data, scales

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
