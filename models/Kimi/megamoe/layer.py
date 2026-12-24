# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.1 Stable LatentMoE with EP32 traffic folded onto a pair."""

from typing import NamedTuple

import torch

from models.Kimi.megamoe.ops import CHUNK, LATENT, LOCAL_EXPERTS, TOP_K, Experts, _check


WIDTH = 7168
INTERMEDIATE = 3072
SHARED = 6144 // 8
ROUTED = 32 * LOCAL_EXPERTS
BF = torch.bfloat16


class PackedLinear(NamedTuple):
    """Input-major NZ matrix with optional FP8 group-32 scales."""

    data: torch.Tensor
    scales: torch.Tensor | None


Linear = torch.Tensor | PackedLinear


class FeedForward(NamedTuple):
    gate_up: Linear
    down: Linear


class ExpertMatrices(NamedTuple):
    gate_up: torch.Tensor
    gate_up_scales: torch.Tensor
    down: torch.Tensor
    down_scales: torch.Tensor


class Weights(NamedTuple):
    router: torch.Tensor
    bias: torch.Tensor
    latent_down: Linear
    gamma: torch.Tensor
    latent_up: Linear
    shared: FeedForward
    experts: ExpertMatrices


def pack_linear(matrix, device, scales=None):
    """Convert an output-major BF16 or MXFP8 linear weight once at load time."""
    import torch_npu

    n, k = matrix.shape
    if n % 16 or k % 64:
        raise ValueError("Invalid K3.1 linear shape")
    _check(matrix, (n, k), BF if scales is None else torch.float8_e4m3fn, matrix.device)
    packed = None
    if scales is not None:
        _check(scales, (n, k // 32), torch.uint8, scales.device)
        packed = scales.to(device).view(n, k // 64, 2).transpose(0, 1).contiguous()
    data = torch_npu.npu_format_cast(matrix.to(device).t().contiguous(), 29)
    return PackedLinear(data, packed)


def _linear(x, w: Linear, n, gamma=None, eps=1.0e-5):
    """Apply optional post-combine norm, fusing it with MXFP8 quantization."""
    import torch_npu

    k = x.shape[1]
    if isinstance(w, PackedLinear):
        data, scales = w
        _check(data, (k, n), BF if scales is None else torch.float8_e4m3fn, x.device)
        if scales is not None:
            _check(scales, (k // 64, n, 2), torch.uint8, x.device)
            if gamma is None:
                a, s = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            else:
                a, s, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
                    x, gamma, beta=None, epsilon=eps, round_mode="rint", dst_type=torch.float8_e4m3fn,
                )
            return torch_npu.npu_quant_matmul(
                a, data, scales, pertoken_scale=s, output_dtype=BF, scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu, group_sizes=[1, 1, 32],
            )
    else:
        _check(w, (n, k), BF, x.device)
        data = w.t()
    if gamma is not None:
        x, _ = torch_npu.npu_rms_norm(x, gamma, eps)
    return torch.mm(x, data)


def pack_experts(w: ExpertMatrices, device):
    """Pack output-major FP4 checkpoint bytes and group-32 E8M0 scales once.

    Two consecutive K values share a byte, low nibble first. Each 128-column
    panel holds 32-element K fragments. Scale pairs follow L0B groups of 16.
    """
    def pack(data, scales, n, k):
        _check(data, (LOCAL_EXPERTS, n, k // 2), torch.uint8, data.device)
        _check(scales, (LOCAL_EXPERTS, n, k // 32), torch.uint8, scales.device)
        raw = data.to(device).view(LOCAL_EXPERTS, n // 128, 128, k // 32, 16)
        sf = scales.to(device).view(LOCAL_EXPERTS, n // 128, 8, 16, k // 64, 2)
        return raw.transpose(2, 3).contiguous(), sf.transpose(3, 4).contiguous()

    first = pack(w.gate_up, w.gate_up_scales, 2 * INTERMEDIATE, LATENT)
    second = pack(w.down, w.down_scales, LATENT, INTERMEDIATE)
    return ExpertMatrices(*first, *second)


def feed_forward(op: Experts, x, weights: FeedForward):
    """TP8 SiTU MLP for shared or first-layer dense weights."""
    down = weights.down
    inner = down.data.size(0) if isinstance(down, PackedLinear) else down.size(1)
    _check(x, (x.size(0), WIDTH), BF, op.device)
    if inner not in (SHARED, 33792 // 8):
        raise ValueError("Expected a TP8 shared or dense shard")
    gathered = op.pair.gather(x, group=8)
    hidden = op.situ(_linear(gathered, weights.gate_up, 2 * inner))
    partial = _linear(hidden, down, WIDTH)
    return op.pair.scatter(partial, group=8)


def route(x, weight, bias):
    """The correction bias changes the selected indices only."""
    import torch_npu

    logits = torch.mm(x, weight.t(), out_dtype=torch.float32)
    probability, ids, _ = torch_npu.npu_moe_gating_top_k(
        logits, k=TOP_K, bias=bias, k_group=1, group_count=1, group_select_mode=1,
        renorm=0, norm_type=1, out_flag=False, routed_scaling_factor=1.0, eps=1e-20,
    )
    return ids, probability


def mega_moe(op: Experts, x, w: Weights, *, prefill=False, eps=1.0e-5):
    """Map local, post-attention normalized tokens to a local FFN delta."""
    rows = x.size(0)
    if not 1 <= rows <= 3200 or not 0 < eps < float("inf"):
        raise ValueError("Expected 1..3200 local rows and a finite positive RMSNorm epsilon")
    _check(x, (rows, WIDTH), BF, op.device)
    _check(w.router, (ROUTED, WIDTH), BF, op.device)
    _check(w.bias, (ROUTED,), torch.float32, op.device)
    _check(w.gamma, (LATENT,), BF, op.device)
    ids, probability = route(x, w.router, w.bias)
    shared = feed_forward(op, x, w.shared)
    latent = _linear(x, w.latent_down, LATENT)
    parts = []
    for start in range(0, rows, CHUNK):
        chunk = slice(start, start + CHUNK)
        delta, _ = op.routed(latent[chunk], ids[chunk], probability[chunk], w.experts, prefill=prefill)
        parts.append(delta)
    merged = torch.cat(parts) if len(parts) > 1 else parts[0]
    return _linear(merged, w.latent_up, WIDTH, w.gamma, eps) + shared
