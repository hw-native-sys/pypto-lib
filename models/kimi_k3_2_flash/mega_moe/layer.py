# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.2 Flash Decode MegaMoE on one EP8/TP8 group."""

import ctypes as ct
import math
import os
from pathlib import Path
from typing import NamedTuple

import torch

from models.Kimi.megamoe.layer import ExpertMatrices
from models.Kimi.megamoe.ops import _check, _ptr
from models.kimi_k3_2_flash.mega_moe.config import (
    INTERMEDIATE, LATENT, LOCAL, MAX_ROWS, ROUTED, SHARD, TOP_K, WIDTH, WORLD,
)


BF = torch.bfloat16
MX = torch.float8_e4m3fn
DENSE_SHAPES = ((WIDTH, LATENT), (LATENT, WIDTH), (WIDTH, 2 * SHARD), (SHARD, WIDTH))
EXPERT_SHAPES = ((2 * INTERMEDIATE, LATENT), (LATENT, INTERMEDIATE))


class Projection(NamedTuple):
    data: torch.Tensor
    scale: torch.Tensor | None


class Weights(NamedTuple):
    router: torch.Tensor
    bias: torch.Tensor
    norm: torch.Tensor
    latent_down: Projection
    latent_up: Projection
    shared_gate_up: Projection
    shared_down: Projection
    experts: ExpertMatrices


def _nd(tensor):
    """Convert a TorchNPU NZ carrier once during checkpoint loading."""
    if tensor.device.type == "npu":
        import torch_npu

        if torch_npu.get_npu_format(tensor) in (29, 50):
            return torch_npu.npu_format_cast(tensor, 2)
    return tensor


def _bytes(tensor, shape):
    if tensor.dtype not in (torch.uint8, torch.int8, MX, getattr(torch, "float8_e8m0fnu", None)):
        raise TypeError("Expected packed bytes or a one-byte floating point carrier")
    _check(tensor, shape, tensor.dtype, tensor.device)
    return _nd(tensor).view(torch.uint8)


def pack_projection(matrix, scale=None):
    """Pack a logical [K, N] matrix with optional E8M0 scales in either supported axis order."""
    k, n = matrix.shape
    if (k, n) not in DENSE_SHAPES:
        raise ValueError("Invalid K3.2 Flash latent or shared projection")
    _check(matrix, (k, n), MX if scale is not None else BF, matrix.device)
    c0 = 16 if scale is None else 32
    data = _nd(matrix).t().reshape(n // 128, 128, k // c0, c0).transpose(1, 2).contiguous()
    if scale is None:
        return Projection(data, None)
    if scale.device != matrix.device:
        raise ValueError("Projection data and scales must be on the same device")
    if scale.shape == (n, k // 64, 2):
        factors = _bytes(scale, (n, k // 64, 2)).transpose(0, 1)
    else:
        factors = _bytes(scale, (k // 64, n, 2))
    factors = factors.reshape(k // 64, n // 128, 8, 16, 2)
    return Projection(data.view(torch.uint8), factors.permute(1, 2, 0, 3, 4).contiguous())


def pack_experts(w1, w2, descale_w1, descale_w2):
    """Pack all 72 local FP4 experts. Gate precedes up and the low nibble comes first."""
    if any(t.device != w1.device for t in (w2, descale_w1, descale_w2)):
        raise ValueError("Expert data and scales must be on the same device")

    def panels(raw, scale, n, k):
        codes = _bytes(raw, (LOCAL, n, k // 2)).view(LOCAL, n // 128, 128, k // 32, 16)
        factors = _bytes(scale, (LOCAL, n, k // 64, 2)).view(LOCAL, n // 128, 8, 16, k // 64, 2)
        return codes.transpose(2, 3).contiguous(), factors.transpose(3, 4).contiguous()

    return ExpertMatrices(*panels(w1, descale_w1, *EXPERT_SHAPES[0]), *panels(w2, descale_w2, *EXPERT_SHAPES[1]))


def _projection_ptrs(projections, device):
    args = []
    for (data, scale), (k, n) in zip(projections, DENSE_SHAPES, strict=True):
        if scale is None:
            _check(data, (n // 128, k // 16, 128, 16), BF, device)
            args.extend((_ptr(data), None))
        else:
            _check(data, (n // 128, k // 32, 128, 32), torch.uint8, device)
            _check(scale, (n // 128, 8, k // 64, 16, 2), torch.uint8, device)
            args.extend((_ptr(data), _ptr(scale)))
    return args


def _check_rows(rows):
    if not 4 <= rows <= MAX_ROWS or rows % 4:
        raise ValueError("Decode needs 4..512 local tokens in multiples of four")


def window_bytes(rows):
    """Payload bytes per rank, excluding the control header."""
    _check_rows(rows)
    dispatch = (WORLD - 1) * rows * (TOP_K * 4 + LATENT + LATENT // 32)
    return ((dispatch + 511) & ~511) + rows * max(WORLD * WIDTH, TOP_K * LATENT) * 2


class MegaMoE:
    """Bind immutable packed weights and the ordered EP8/TP8 stream before capture."""

    def __init__(self, group, weights: Weights, *, norm_eps=1.0e-6, route_scale=1.0, eplb_mode="no_eplb",
                 library=None):
        if group.world != WORLD or not 0 <= group.rank < WORLD:
            raise ValueError("K3.2 Flash requires the same eight ranks for EP and TP")
        self.eps = ct.c_float(norm_eps)
        self.route_scale = ct.c_float(route_scale)
        if not 0 < self.eps.value < math.inf or not math.isfinite(self.route_scale.value):
            raise ValueError("Expected finite routing scale and finite positive RMSNorm epsilon")
        if eplb_mode not in ("no_eplb", "eplb"):
            raise ValueError("Expected no_eplb or eplb")
        self.group = group
        self.weights = weights
        self.cores = min(group.cubes, group.workers // 2, 32)
        if self.cores < 1:
            raise ValueError("At least one Cube and two Vector workers are required")
        device = group.device
        _check(weights.router, (ROUTED, WIDTH), BF, device)
        _check(weights.bias, (ROUTED,), torch.float32, device)
        _check(weights.norm, (LATENT,), torch.float32, device)
        if len(weights.experts) != 4:
            raise ValueError("Expected two packed expert matrices and their scales")
        for i, (n, k) in enumerate(EXPERT_SHAPES):
            _check(weights.experts[i * 2], (LOCAL, n // 128, k // 32, 128, 16), torch.uint8, device)
            _check(weights.experts[i * 2 + 1], (LOCAL, n // 128, 8, k // 64, 16, 2), torch.uint8, device)
        projections = (weights.latent_down, weights.latent_up, weights.shared_gate_up, weights.shared_down)
        mx = [p.scale is not None for p in projections]
        if mx[0] != mx[1] or mx[2] != mx[3]:
            raise ValueError("Latent and shared projections must each use a matching pair of dtypes")
        self.dense = _projection_ptrs(projections, device)
        if library is None:
            root = Path(__file__).resolve().parents[3]
            build = Path(os.getenv("PYPTO_PROG_BUILD_DIR", root / "build_output"))
            library = build / "kimi_k3_2_flash" / f"mega_moe_{int(mx[0])}{int(mx[2])}.so"
        self.lib = ct.CDLL(str(library))
        self.lib.run_flash.restype = None
        if self.lib.flash_mode() != (int(mx[0]) * 2 + int(mx[2])):
            raise ValueError("The shared library and packed projection dtypes disagree")
        self.balanced = int(eplb_mode == "eplb")

    def _check_input(self, x):
        if not self.group.handle or torch.npu.current_stream(self.group.device) != self.group.stream:
            raise RuntimeError("Use the stream that owns the peer windows")
        rows = x.size(0)
        _check(x, (rows, WIDTH), BF, self.group.device)
        if self.group.capacity < window_bytes(rows):
            raise ValueError("The peer window is too small for this token count")
        return rows

    def __call__(self, x):
        """Compute the complete local FFN delta in one mixed launch."""
        return self.with_routes(x)[0]

    def with_routes(self, x):
        """Return the FFN delta and the exact Top-16 IDs and weights used inside that launch."""
        rows = self._check_input(x)
        ids = x.new_empty((rows, TOP_K), dtype=torch.int32)
        prob = x.new_empty((rows, TOP_K), dtype=torch.float32)
        y = self._mixed(x, ids, prob, _ptr(self.weights.router), _ptr(self.weights.bias))
        return y, ids, prob

    def from_routes(self, x, ids, probability):
        """Consume global IDs and weights verbatim, including in load balancing mode."""
        rows = self._check_input(x)
        _check(ids, (rows, TOP_K), torch.int32, self.group.device)
        _check(probability, (rows, TOP_K), torch.float32, self.group.device)
        return self._mixed(x, ids, probability, None, None)

    def _mixed(self, x, ids, probability, router, bias):
        rows = x.size(0)
        p = self.group
        limit = rows * WORLD * TOP_K
        out = torch.empty_like(x)
        shared = x.new_empty((WORLD * rows, 2 * SHARD))
        latent = x.new_empty((rows, LATENT))
        expanded = x.new_empty((limit, LATENT), dtype=torch.uint8)
        factors = x.new_empty((limit, LATENT // 32), dtype=torch.uint8)
        origin = ids.new_empty((limit + 1,))
        hist = ids.new_empty((2 * self.cores, 128))
        counts = ids.new_empty((LOCAL,), dtype=torch.int64)
        scratch = x.new_empty((self.lib.flash_scratch(rows, self.cores),))
        tensors = (*self.weights.experts, self.weights.norm, shared, latent, expanded, factors, origin, hist,
                   counts, scratch, out)
        self.lib.run_flash(
            ct.c_void_p(p.stream.npu_stream), p.context, _ptr(x), _ptr(ids), _ptr(probability),
            *self.dense, *map(_ptr, tensors), p.rank, rows, self.cores, self.eps,
            router, bias, self.route_scale, self.balanced,
        )
        return out
