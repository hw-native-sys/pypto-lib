# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pack Kimi MegaMoE projection and expert weights into Cube panels."""

from typing import NamedTuple

import torch

from models.Kimi.megamoe.ops import _check


_FP4_CARRIERS = (torch.uint8, torch.int8, torch.float8_e4m3fn)
_SCALE_CARRIERS = (torch.uint8,)
if hasattr(torch, "float8_e8m0fnu"):
    _SCALE_CARRIERS += (torch.float8_e8m0fnu,)


class Projection(NamedTuple):
    """NZ panels of 128 output channels with optional paired E8M0 scales."""

    data: torch.Tensor
    scale: torch.Tensor | None


class ExpertMatrices(NamedTuple):
    """Gate/Up and Down in kernel argument order, each followed by its scales."""

    gate_up: torch.Tensor
    gate_up_scales: torch.Tensor
    down: torch.Tensor
    down_scales: torch.Tensor


def _nd(tensor):
    """Read the logical axes of TorchNPU NZ weights before rearranging bytes."""
    if tensor.device.type == "npu":
        import torch_npu

        if torch_npu.get_npu_format(tensor) in (29, 50):
            return torch_npu.npu_format_cast(tensor, 2)
    return tensor


def _bytes(tensor, shape, device, carriers):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected a tensor of shape {shape}")
    if tensor.dtype not in carriers:
        raise TypeError(f"Expected one of {carriers} for {shape}, got {tensor.dtype}")
    _check(tensor, shape, tensor.dtype, device)
    return _nd(tensor).view(torch.uint8)


def _weight_panels(data, fragment):
    # [..., N, packed K] -> [..., N/128, fragments, 128, fragment].
    tiles = data.unflatten(-2, (-1, 128)).unflatten(-1, (-1, fragment))
    return tiles.transpose(-3, -2).contiguous()


def _scale_panels(scale):
    # [..., N, K/64, 2] -> [..., N/128, 8, K/64, 16, 2].
    return scale.unflatten(-3, (-1, 8, 16)).transpose(-3, -2).contiguous()


def _projection_scales(matrix, scale):
    """Check [K, N] weights and return a [K/64, N, 2] byte view for MXFP8."""
    k, n = matrix.shape
    if k % 64 or n % 128:
        raise ValueError("Expected a Kimi projection with K divisible by 64 and N divisible by 128")
    dtype = torch.bfloat16 if scale is None else torch.float8_e4m3fn
    _check(matrix, (k, n), dtype, matrix.device)
    if scale is None:
        return None
    if scale.shape == (n, k // 64, 2):
        return _bytes(scale, (n, k // 64, 2), matrix.device, _SCALE_CARRIERS).transpose(0, 1)
    return _bytes(scale, (k // 64, n, 2), matrix.device, _SCALE_CARRIERS)


def projection_panels(matrix, scale):
    """Pack BF16 or E4M3 [K, N] with optional E8M0 pairs along K."""
    pairs = _projection_scales(matrix, scale)
    if pairs is None:
        return Projection(_weight_panels(_nd(matrix).t(), 16), None)
    data = _nd(matrix).view(torch.uint8).t()
    return Projection(_weight_panels(data, 32), _scale_panels(pairs.transpose(0, 1)))


def expert_panels(w1, w2, descale_w1, descale_w2, *, local, latent, intermediate):
    """Pack E2M1 [E, N, K/2] and E8M0 [E, N, K/64, 2]. The low nibble comes first."""
    def pack(weight, scale, n, k):
        codes = _bytes(weight, (local, n, k // 2), w1.device, _FP4_CARRIERS)
        pairs = _bytes(scale, (local, n, k // 64, 2), w1.device, _SCALE_CARRIERS)
        return _weight_panels(codes, 16), _scale_panels(pairs)

    gate_up = pack(w1, descale_w1, 2 * intermediate, latent)
    down = pack(w2, descale_w2, latent, intermediate)
    return ExpertMatrices(*gate_up, *down)
