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

from models.Kimi.megamoe.ops import _check, _ptr, projection_ptrs
from models.Kimi.megamoe.packing import ExpertMatrices, Projection, expert_panels, projection_panels
from models.kimi_k3_2_flash.mega_moe.config import (
    INTERMEDIATE, LATENT, LOCAL, MAX_ROWS, ROUTED, SHARD, TOP_K, WIDTH, WORLD,
)


BF = torch.bfloat16
DENSE_SHAPES = ((WIDTH, LATENT), (LATENT, WIDTH), (WIDTH, 2 * SHARD), (SHARD, WIDTH))
EXPERT_SHAPES = ((2 * INTERMEDIATE, LATENT), (LATENT, INTERMEDIATE))


class Weights(NamedTuple):
    router: torch.Tensor
    bias: torch.Tensor
    norm: torch.Tensor
    latent_down: Projection
    latent_up: Projection
    shared_gate_up: Projection
    shared_down: Projection
    experts: ExpertMatrices


def pack_projection(matrix, scale=None):
    """Pack a [K, N] BF16 or E4M3 matrix with optional paired E8M0 scales."""
    if matrix.shape not in DENSE_SHAPES:
        raise ValueError("Invalid K3.2 Flash latent or shared projection")
    return projection_panels(matrix, scale)


def pack_experts(w1, w2, descale_w1, descale_w2):
    """Pack all 72 local FP4 experts. Gate precedes Up and the low nibble comes first."""
    return expert_panels(
        w1, w2, descale_w1, descale_w2,
        local=LOCAL, latent=LATENT, intermediate=INTERMEDIATE,
    )


def _check_rows(rows):
    if not 4 <= rows <= MAX_ROWS or rows % 4:
        raise ValueError("Decode needs 4..512 local tokens in multiples of four")


def window_bytes(rows):
    """Payload bytes per rank, excluding the control header."""
    _check_rows(rows)
    dispatch = (WORLD - 1) * rows * (TOP_K * 4 + LATENT + LATENT // 32)
    return ((dispatch + 511) & ~511) + rows * max(WORLD * WIDTH, TOP_K * LATENT) * 2


def plan_expert_order(counts):
    """Spread a layer's historical routing counts over equal-sized EP8 shards."""
    if (not isinstance(counts, torch.Tensor) or counts.device.type != "cpu" or counts.shape != (ROUTED,)
            or counts.dtype not in (torch.int32, torch.int64) or (counts < 0).any()):
        raise ValueError("Expected a nonnegative CPU integer count for every routed expert")
    # Alternate the rank order for successive groups of eight experts.
    ranked = counts.argsort(descending=True, stable=True).view(LOCAL, WORLD)
    ranked[1::2] = ranked[1::2].flip(1)
    return ranked.t().contiguous().int()


def _placement(order, device):
    """Invert the packing order once. The public router always returns logical IDs."""
    if order is None:
        return None
    if not isinstance(order, torch.Tensor) or order.device.type != "cpu":
        raise ValueError("Expected a CPU expert order")
    if tuple(order.shape) != (WORLD, LOCAL) or order.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer logical IDs for every physical slot")
    logical, physical = order.flatten().sort()
    if not torch.equal(logical, torch.arange(ROUTED, device="cpu", dtype=logical.dtype)):
        raise ValueError("Every logical expert must appear exactly once")
    return physical.to(device=device, dtype=torch.int32)


class MegaMoE:
    """Bind the EP8/TP8 stream and immutable weights before graph capture.

    expert_order[r, i] is the logical ID packed into slot i of rank r.
    Supply the same CPU permutation on all ranks, or omit it for contiguous shards.
    """

    def __init__(self, group, weights: Weights, *, norm_eps=1.0e-6, route_scale=1.0, eplb_mode="no_eplb",
                 expert_order=None, library=None):
        if group.world != WORLD or not 0 <= group.rank < WORLD:
            raise ValueError("K3.2 Flash requires the same eight ranks for EP and TP")
        self.eps = ct.c_float(norm_eps)
        self.route_scale = ct.c_float(route_scale)
        if not 0 < self.eps.value < math.inf or not math.isfinite(self.route_scale.value):
            raise ValueError("Expected finite routing scale and finite positive RMSNorm epsilon")
        if eplb_mode not in ("no_eplb", "eplb"):
            raise ValueError("Expected no_eplb or eplb")
        if expert_order is not None and eplb_mode != "no_eplb":
            raise ValueError("Synthetic slot assignment cannot be combined with static expert placement")
        self.placement = _placement(expert_order, group.device)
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
        self.dense = projection_ptrs(projections, DENSE_SHAPES, device)
        if library is None:
            root = Path(__file__).resolve().parents[3]
            build = Path(os.getenv("PYPTO_PROG_BUILD_DIR", root / "build_output"))
            library = build / "kimi_k3_2_flash" / f"mega_moe_{int(mx[0])}{int(mx[2])}.so"
        self.lib = ct.CDLL(str(library))
        self.lib.run_flash_placed.restype = None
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
        self.lib.run_flash_placed(
            ct.c_void_p(p.stream.npu_stream), p.context, _ptr(x), _ptr(ids), _ptr(probability),
            *self.dense, *map(_ptr, tensors), p.rank, rows, self.cores, self.eps,
            router, bias, self.route_scale, self.balanced,
            _ptr(self.placement) if self.placement is not None else None,
        )
        return out
