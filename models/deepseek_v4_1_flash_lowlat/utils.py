# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host packing and numerical reference utilities for batch-one decode."""

from dataclasses import dataclass

import torch

from models.deepseek_v4_1_flash_lowlat.decode_shapes import E8M0_ONE, M_TILE, MX_GROUP

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
FP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass(frozen=True)
class MXWeight:
    """Physical payload and MX_B_NN E8M0 backing with logical K and N."""

    payload: torch.Tensor
    scales: torch.Tensor
    k: int
    n: int
    fp4: bool


def rms_norm(x, weight, eps):
    value = x.float()
    return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps) * weight.float()).bfloat16()


def rope(x, cos, sin, *, inverse=False):
    """Rotate the trailing pairs with the token-major tables."""
    channels = cos.shape[-1] * 2
    raw = x[..., -channels:].float().unflatten(-1, (-1, 2))
    cos = cos.float()
    sin = sin.float() * (-1.0 if inverse else 1.0)
    while cos.ndim < raw.ndim - 1:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    even, odd = raw.unbind(-1)
    result = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return torch.cat((x[..., :-channels], result.flatten(-2).to(x.dtype)), dim=-1)


def decode_e8m0(codes):
    return torch.ldexp(torch.ones_like(codes, dtype=torch.float32), codes.to(torch.int32) - E8M0_ONE)


def quantize_activation(x, *, upward=False, valid_cols=None):
    """Quantize ND rows in group-32 E4M3 and return logical E8M0 bytes."""
    groups = x.float().unflatten(-1, (-1, MX_GROUP))
    maxima = groups.abs().amax(-1)
    if upward:
        exponents = (maxima.clamp_min(1e-4) * (1.0 / FP8_MAX)).double().log2().ceil()
    else:
        _, exponents = torch.frexp(maxima)
        exponents = exponents - 9
    codes = (exponents + E8M0_ONE).clamp(0, 254).to(torch.uint8)
    normalized = groups / decode_e8m0(codes).unsqueeze(-1)
    if not upward:
        normalized = torch.where(codes.unsqueeze(-1) != 0, normalized, 0.0)
    payload = normalized.clamp(-FP8_MAX, FP8_MAX).to(FP8)
    payload = payload.flatten(-2)
    if valid_cols is not None:
        payload = payload.contiguous()
        payload.view(torch.uint8)[..., valid_cols:] = 0
        codes[..., valid_cols // MX_GROUP:] = E8M0_ONE
    return payload, codes


def pack_a_scales(codes):
    rows, groups = codes.shape[-2:]
    if rows % M_TILE or groups % 2:
        raise ValueError("MX_A_ZZ requires a multiple of 16 rows and paired groups")
    return codes.unflatten(-2, (-1, M_TILE)).unflatten(-1, (-1, 2)).transpose(-3, -2).contiguous().reshape_as(codes)


def pack_b_scales(codes):
    groups, columns = codes.shape[-2:]
    if groups % 2 or columns % 16:
        raise ValueError("MX_B_NN requires paired groups and a multiple of 16 columns")
    tiled = codes.unflatten(-2, (-1, 2)).unflatten(-1, (-1, 16))
    return tiled.movedim((-4, -3, -2, -1), (-3, -1, -4, -2)).contiguous().reshape_as(codes)


def unpack_b_scales(codes):
    groups, columns = codes.shape[-2:]
    tiled = codes.reshape(*codes.shape[:-2], columns // 16, groups // 2, 16, 2)
    return tiled.movedim((-3, -1, -4, -2), (-4, -3, -2, -1)).contiguous().reshape_as(codes)


def pack_mx_weight(payload, scales, *, k_pad=None, n_pad=None, fp4=False):
    """Pack logical [K,N] nibbles or E4M3 values, extending scale groups with 1.0."""
    k, n = payload.shape[-2:]
    k_pad = k if k_pad is None else k_pad
    n_pad = n if n_pad is None else n_pad
    if k % MX_GROUP or k_pad % 64 or n_pad % 32 or k_pad < k or n_pad < n:
        raise ValueError("invalid logical MX shape or physical carrier")
    if scales.shape != (*payload.shape[:-2], k // MX_GROUP, n):
        raise ValueError("MX weights require one scale per group-32 along K")
    if scales.dtype != torch.uint8 or torch.any(scales == 255):
        raise ValueError("MX weights require finite E8M0 byte codes")
    if fp4 and (payload.dtype != torch.uint8 or torch.any(payload > 15)):
        raise ValueError("MXFP4 payload must contain one nibble per element")
    if not fp4 and payload.dtype != FP8:
        raise ValueError("MXFP8 payload must contain E4M3 values")
    padded = torch.zeros((*payload.shape[:-2], k_pad, n_pad), dtype=torch.uint8)
    padded[..., :k, :n] = payload.contiguous().view(torch.uint8)
    codes = torch.full((*payload.shape[:-2], k_pad // MX_GROUP, n_pad), E8M0_ONE, dtype=torch.uint8)
    codes[..., :k // MX_GROUP, :n] = scales
    if fp4:
        data = (padded[..., ::2] | (padded[..., 1::2] << 4)).contiguous()
    else:
        data = padded.unflatten(-1, (-1, 32)).transpose(-3, -2).contiguous().reshape_as(padded).view(FP8)
    return MXWeight(data, pack_b_scales(codes), k, n, fp4)


def pack_routed_panels(payload, band_width):
    """Repack the [K,N/2] MXFP4 payload to contiguous K-by-N panels.

    Each W2 output band starts a separate N-panel sequence. W1 and W3 use
    one band of the full local intermediate width. Scales retain MX_B_NN.
    The flat byte axis distinguishes this format from row-major MXFP4.
    """
    k, half_n = payload.shape[-2:]
    n = 2 * half_n
    if payload.dtype != torch.uint8 or band_width <= 0 or k == 0 or n == 0 or n % band_width or band_width % 64 or k % 64:
        raise ValueError("routed payload requires uint8 and aligned K and N bands")
    panels = []
    for band in range(0, n, band_width):
        end = band + band_width
        col = band
        while col < end:
            remaining = end - col
            width = 256 if remaining >= 256 else 128 if remaining >= 128 else 64
            panels.append(payload[..., :, col // 2:(col + width) // 2].contiguous().flatten(-2))
            col += width
    return torch.cat(panels, dim=-1)


def _pack_resident_mk2_payload(source: torch.Tensor, k: int, width: int, band: int) -> torch.Tensor:
    if source.device.type != "cpu" or source.dtype != torch.uint8 or source.ndim != 2:
        raise ValueError("resident MK2 expects a CPU uint8 [experts, packed bytes] payload")
    if source.shape[1] != k * width // 2:
        raise ValueError("resident MK2 payload has the wrong packed size")
    experts = source.shape[0]
    packed = torch.empty_like(source, memory_format=torch.contiguous_format)
    for begin in range(0, width, band):
        end = begin + band
        col = begin
        while col < end:
            panel = min(256, end - col)
            first, last = col * k // 2, (col + panel) * k // 2
            raw = source[:, first:last].reshape(experts, k // 128, 8, 16, panel // 32, 16)
            codes = torch.stack((raw & 15, raw >> 4), dim=-1)
            fractals = codes.permute(0, 1, 4, 2, 3, 5, 6).reshape(experts, k // 128, panel // 32, 8, 512)
            packed[:, first:last] = (fractals[..., :256] | (fractals[..., 256:] << 4)).flatten(1)
            col += panel
    return packed


def unpack_mx_weight(weight, *, padded=False):
    """Restore logical ND payload and scales from the device format."""
    data = weight.payload
    scales = unpack_b_scales(weight.scales)
    if weight.fp4:
        payload = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    else:
        k, n = data.shape[-2:]
        payload = data.reshape(*data.shape[:-2], n // 32, k, 32).transpose(-3, -2)
        payload = payload.contiguous().reshape_as(data)
    if padded:
        return payload, scales
    return payload[..., :weight.k, :weight.n], scales[..., :weight.k // MX_GROUP, :weight.n]


def weight_values(weight):
    """Decode the physical carrier to float32 for reference matmul."""
    payload, codes = unpack_mx_weight(weight, padded=True)
    if weight.fp4:
        level = torch.tensor(FP4_LEVELS, dtype=torch.float32)[(payload & 7).long()]
        values = torch.where((payload & 8) != 0, -level, level)
    else:
        values = payload.float()
    return values * decode_e8m0(codes).repeat_interleave(MX_GROUP, dim=-2)


def activation_values(payload, codes):
    return payload.float() * decode_e8m0(codes).repeat_interleave(MX_GROUP, dim=-1)


def weight_fixture(k, n, generator, *, k_pad=None, n_pad=None, fp4=False):
    """Generate bounded deterministic MX weights with non-unit scales."""
    if fp4:
        payload = torch.randint(0, 16, (k, n), generator=generator, dtype=torch.uint8)
    else:
        payload = torch.randint(-6, 7, (k, n), generator=generator).to(FP8)
    codes = torch.randint(119, 122, (k // MX_GROUP, n), generator=generator, dtype=torch.uint8)
    return pack_mx_weight(payload, codes, k_pad=k_pad, n_pad=n_pad, fp4=fp4)


def check_weight_packing():
    """Check the logical 288-channel shard and both physical zero-tail axes."""
    generator = torch.Generator().manual_seed(0)
    for fp4 in (False, True):
        for k, n, k_pad, n_pad in (
            (64, 288, 64, 320),
            (288, 64, 320, 64),
        ):
            weight = weight_fixture(k, n, generator, k_pad=k_pad, n_pad=n_pad, fp4=fp4)
            payload, scales = unpack_mx_weight(weight, padded=True)
            raw = payload.contiguous().view(torch.uint8)
            torch.testing.assert_close(raw[k:, :], torch.zeros_like(raw[k:, :]))
            torch.testing.assert_close(raw[:, n:], torch.zeros_like(raw[:, n:]))
            for tail in (scales[k // MX_GROUP:, :], scales[:, n:]):
                torch.testing.assert_close(tail, torch.full_like(tail, E8M0_ONE))
            logical_payload, logical_scale = unpack_mx_weight(weight)
            repacked = pack_mx_weight(logical_payload, logical_scale, k_pad=k_pad, n_pad=n_pad, fp4=fp4)
            torch.testing.assert_close(repacked.payload.view(torch.uint8), weight.payload.view(torch.uint8))
            torch.testing.assert_close(repacked.scales, weight.scales)
    labels = torch.arange(32, dtype=torch.uint8).reshape(2, 16)
    torch.testing.assert_close(pack_b_scales(labels).flatten(), labels.T.contiguous().flatten())
    print("MXFP4/MXFP8 carrier, scale packing, and zero-tail checks passed")


if __name__ == "__main__":
    check_weight_packing()
