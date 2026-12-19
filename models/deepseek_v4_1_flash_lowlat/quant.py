# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 device and host quantization, checkpoint layouts, and weight fixtures."""

import torch

from .config import (
    COMPRESSED_CACHE_BYTES,
    COMPRESSED_CACHE_GROUP,
    ROUTED_INTER_TILE,
    ROUTED_W13_K_TILE,
    ROUTED_W13_N_TILE,
    WINDOW_CACHE_BYTES,
    WINDOW_CACHE_GROUP,
)
from .config import (
    FLASH as M,
)

# model config
MX_GROUP = M.weight_block_size[0]

FP4_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

# tiling
QUANT_K_TILE = 256


def decode_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """Decode UE8M0 storage codes into FP32 powers of two."""
    codes = scale.contiguous().view(torch.uint8)
    return torch.exp2(codes.to(torch.float32) - 127.0)


def pack_fp4_e2m1(indices: torch.Tensor) -> torch.Tensor:
    """Pack E2M1 indices along the last axis, even columns in the low nibble."""
    if indices.shape[-1] % 2 or indices.is_floating_point() or ((indices < 0) | (indices > 15)).any():
        raise ValueError("FP4 packing requires pairs of integer E2M1 indices in [0, 15]")
    indices = indices.to(torch.uint8)
    return indices[..., ::2] | (indices[..., 1::2] << 4)


def unpack_fp4_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Decode packed E2M1 bytes to FP32 values, including signed zero."""
    indices = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    return FP4_VALUES.to(packed.device)[indices.long()]


def pack_fp4_panels(weight_kn_or_indices: torch.Tensor, n_tile: int) -> torch.Tensor:
    """Pack logical [..., K, N] E2M1 values or integer codes into contiguous N panels."""
    weight = weight_kn_or_indices
    if n_tile <= 0 or n_tile % 2 or weight.shape[-1] % n_tile:
        raise ValueError("N must be divisible by a positive even FP4 panel width")
    if weight.is_floating_point():
        value = weight.float()
        levels = FP4_VALUES[:8].to(value.device)
        magnitude = value.abs()
        indices = torch.searchsorted(levels, magnitude.contiguous()).clamp_max(7)
        if (levels[indices] != magnitude).any():
            raise ValueError("FP4 panel values must be representable in E2M1")
        weight = indices.to(torch.uint8) | (value.signbit().to(torch.uint8) << 3)
    packed = pack_fp4_e2m1(weight)
    return packed.unflatten(-1, (-1, n_tile // 2)).transpose(-3, -2).contiguous()


def unpack_fp4_panels(panels: torch.Tensor) -> torch.Tensor:
    """Restore contiguous [..., N panels, K, panel bytes] to logical FP32 [..., K, N]."""
    return unpack_fp4_e2m1(panels.transpose(-3, -2).flatten(-2))


def interleave_w13(w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    """Place matching gate and up strips next to each other in each 128-column panel."""
    strips = [w.unflatten(-1, (-1, ROUTED_INTER_TILE)) for w in (w1, w3)]
    return torch.cat(strips, dim=-1).flatten(-2)


def split_w13(w13: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    panels = w13.unflatten(-1, (-1, ROUTED_W13_N_TILE))
    gate, up = panels.chunk(2, dim=-1)
    return gate.flatten(-2), up.flatten(-2)


def pack_fp4_w13_lanes(w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    """Pack interleaved gate/up panels with each AIV lane's K128 strips contiguous."""
    panels = pack_fp4_panels(interleave_w13(w1, w3), ROUTED_W13_N_TILE)
    strips = panels.unflatten(-2, (-1, 2, ROUTED_W13_K_TILE // 2))
    return strips.transpose(-4, -3).flatten(-3, -2).contiguous()


def unpack_fp4_w13_lanes(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover logical gate and up matrices from [..., panel, lane, K/2, bytes]."""
    strips = weight.unflatten(-2, (-1, ROUTED_W13_K_TILE // 2))
    panels = strips.transpose(-4, -3).flatten(-4, -2)
    return split_w13(unpack_fp4_panels(panels))


def _pack_fp4_fractals(nd: torch.Tensor, k: int, n: int) -> torch.Tensor:
    """Pack the two 256-code halves of each K16 x N32 cell into paired bytes."""
    lead = list(nd.shape[:-2])
    i = len(lead)
    prefix = list(range(i))
    src = nd.reshape(*lead, k // 128, 8, 16, n // 32, 16)
    codes = torch.stack((src & 15, src >> 4), dim=-1)
    cells = codes.permute(*prefix, i, i + 3, i + 1, i + 2, i + 4, i + 5)
    halves = cells.reshape(*lead, k // 128, n // 32, 8, 512)
    return halves[..., :256] | (halves[..., 256:] << 4)


def _unpack_fp4_fractals(packed: torch.Tensor, k: int, n: int) -> torch.Tensor:
    """Restore adjacent-column FP4 bytes from K128 x N32 fractals."""
    lead = list(packed.shape[:-4])
    i = len(lead)
    prefix = list(range(i))
    halves = torch.cat((packed & 15, packed >> 4), dim=-1).reshape(*lead, k // 128, n // 32, 8, 16, 16, 2)
    codes = halves.permute(*prefix, i, i + 2, i + 3, i + 1, i + 4, i + 5)
    return (codes[..., 0] | (codes[..., 1] << 4)).reshape(*lead, k, n // 2)


def pack_routed_w13(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Pack the two full gate/up projections separately in K128 x N32 cells."""
    k, n = gate.shape[-2:]
    if n != M.moe_intermediate_size:
        return pack_fp4_w13_lanes(gate, up)
    leading = gate.shape[:-2]
    packed = torch.stack((pack_fp4_e2m1(gate), pack_fp4_e2m1(up)), dim=-3)
    return _pack_fp4_fractals(packed, k, n).reshape(*leading, n // 64, 2, k // 2, 64)


def pack_routed_w13_scales(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Pack full gate/up MX_B_NN scales per projection."""
    if gate.shape[-1] != M.moe_intermediate_size:
        return pack_mx_b_scale_banks(interleave_w13(gate, up))
    gate_bytes = pack_mx_b_scale_banks(gate).view(torch.uint8)
    up_bytes = pack_mx_b_scale_banks(up).view(torch.uint8)
    return torch.cat((gate_bytes, up_bytes), dim=-1).view(gate.dtype)


def unpack_routed_w13(payload: torch.Tensor, scales: torch.Tensor):
    """Recover both gate/up projections and their logical scale matrices."""
    panels, _, half_k, _ = payload.shape[-4:]
    k = 2 * half_k
    n = panels * ROUTED_INTER_TILE
    if n != M.moe_intermediate_size:
        gate, up = unpack_fp4_w13_lanes(payload)
        sg, su = split_w13(unpack_mx_b_scale(scales.unflatten(-1, (k // MX_GROUP, 2 * n))))
        return gate, up, sg, su
    fractals = payload.reshape(*payload.shape[:-4], 2, k // 128, n // 32, 8, 256)
    gate, up = _unpack_fp4_fractals(fractals, k, n).unbind(dim=-3)
    sg, su = scales.unflatten(-1, (2, k // MX_GROUP, n)).unbind(dim=-3)
    return unpack_fp4_e2m1(gate), unpack_fp4_e2m1(up), unpack_mx_b_scale(sg), unpack_mx_b_scale(su)

def pack_fp8_nz(weight: torch.Tensor) -> torch.Tensor:
    """Pack FP8 [..., K, N] weights into NZ bytes with the same logical shape."""
    *leading, k, n = weight.shape
    blocked = weight.reshape(*leading, k // 16, 16, n // 32, 32)
    return blocked.movedim(-2, -4).contiguous().reshape(weight.shape)


def unpack_fp8_nz(weight: torch.Tensor) -> torch.Tensor:
    """Restore NZ FP8 bytes to logical [..., K, N] weights."""
    *leading, k, n = weight.shape
    blocked = weight.reshape(*leading, n // 32, k // 16, 16, 32)
    return blocked.movedim(-4, -2).contiguous().reshape(weight.shape)


def pack_bf16_nz(weight: torch.Tensor) -> torch.Tensor:
    """Pack BF16 [..., K, N] weights into NZ bytes with the same logical shape."""
    *leading, k, n = weight.shape
    blocked = weight.reshape(*leading, k // 16, 16, n // 16, 16)
    return blocked.movedim(-2, -4).contiguous().reshape(weight.shape)


def pack_mx_b_scale(scale: torch.Tensor) -> torch.Tensor:
    """Pack logical ``[..., K/32, N]`` scales into the MX_B_NN physical order."""
    *leading, k_groups, output_dim = scale.shape
    if k_groups % 2 or output_dim % 16:
        raise ValueError("MX_B_NN requires an even K-group count and an output dimension divisible by 16")
    packed = scale.reshape(*leading, k_groups // 2, 2, output_dim // 16, 16)
    leading_axes = list(range(len(leading)))
    packed = packed.permute(*leading_axes, len(leading) + 2, len(leading), len(leading) + 3, len(leading) + 1)
    return packed.contiguous().reshape(*leading, k_groups, output_dim)


def pack_mx_b_scale_banks(scale: torch.Tensor) -> torch.Tensor:
    """Pack each expert's logical [K/32, N] matrix into one contiguous MX_B_NN row."""
    return pack_mx_b_scale(scale).flatten(-2)


def unstack_mx_b_banks(scale: torch.Tensor, banks: int) -> torch.Tensor:
    """Split K-stacked MX_B_NN bytes into separately packed bank matrices."""
    groups, columns = scale.shape
    bank_groups = groups // banks
    bands = scale.reshape(columns // 16, banks, bank_groups // 2, 16, 2)
    return bands.transpose(0, 1).reshape(banks, bank_groups, columns)


def unpack_mx_b_scale(scale: torch.Tensor) -> torch.Tensor:
    """Unpack the Cube MX_B_NN scale order into logical ``[..., K/32, N]`` rows."""
    *leading, k_groups, output_dim = scale.shape
    if k_groups % 2 or output_dim % 16:
        raise ValueError("MX_B_NN requires an even K-group count and an output dimension divisible by 16")
    logical = scale.reshape(*leading, output_dim // 16, k_groups // 2, 16, 2)
    leading_axes = list(range(len(leading)))
    logical = logical.permute(
        *leading_axes, len(leading) + 1, len(leading) + 3, len(leading), len(leading) + 2
    )
    return logical.contiguous().reshape(*leading, k_groups, output_dim)


def _quantize_mxfp8_activation(
    x: torch.Tensor, *, scale_alg: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    *leading, width = x.shape
    if width % MX_GROUP:
        raise ValueError("MXFP8 activations require the last dimension to be divisible by 32")
    grouped = x.float().reshape(*leading, width // MX_GROUP, MX_GROUP)
    amax = grouped.abs().amax(dim=-1)
    if scale_alg == 0:
        # npu_dynamic_mx_quant defaults to OCP: floor(log2(amax)) - 8.
        codes = _ocp_e8m0_codes_from_amax(amax)
        scale = decode_e8m0(codes)
        reciprocal = torch.where(codes > 0, torch.exp2(127.0 - codes.float()), 0.0)
        normalized = grouped * reciprocal.unsqueeze(-1)
    elif scale_alg == 1:
        scale = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-4) / 448.0)))
        normalized = grouped / scale.unsqueeze(-1)
    else:
        raise ValueError("MXFP8 scale_alg must be 0 (OCP) or 1 (upward)")
    quantized = normalized.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return quantized, scale


# E8M0 has no native dtype in some PyTorch versions, so it is always carried as uint8.
FP8_E4M3_MAX = 448.0

def _ocp_e8m0_codes_from_amax(amax: torch.Tensor) -> torch.Tensor:
    """Compute OCP shared-exponent codes for activations and random weight fixtures."""
    _, exponent = torch.frexp(amax.float())
    codes = exponent.to(torch.int32) - 1 - 8 + 127
    codes = codes.clamp(0, 255)
    return torch.where(amax == 0, torch.zeros_like(codes), codes).to(torch.uint8)


def pack_mx_a_scale(scale: torch.Tensor) -> torch.Tensor:
    m, groups = scale.shape
    if m % 16 or groups % 2:
        raise ValueError("MX_A_ZZ requires rows%16==0 and groups%2==0")
    return scale.reshape(m // 16, 16, groups // 2, 2).permute(0, 2, 1, 3).contiguous().reshape(m, groups)


def golden_mx_a_codes(x: torch.Tensor) -> torch.Tensor:
    groups = x.float().unflatten(-1, (-1, MX_GROUP))
    return pack_mx_a_scale(_ocp_e8m0_codes_from_amax(groups.abs().amax(-1))).flatten()


def quantize_mxfp8_upward_e8m0(
    x: torch.Tensor
):
    """Match the released group-32 MXFP8 quantization and upward scale."""
    value = x.float()
    groups = value.reshape(*value.shape[:-1], -1, MX_GROUP)
    maximum = groups.abs().amax(dim=-1).clamp_min(1e-4)
    # Double precision keeps a one-ULP excess above a power of two from
    # rounding back onto the boundary before ceil.
    scale_exponent = torch.ceil(
        torch.log2((maximum * (1.0 / FP8_E4M3_MAX)).double())
    ).to(torch.int32)
    scale = torch.exp2(scale_exponent).float()
    payload = (
        (groups / scale.unsqueeze(-1))
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape_as(value)
    )
    codes = (scale_exponent + 127).to(torch.uint8)
    return payload, codes


def unpack_quantized_cache(
    cache: torch.Tensor, fp4: bool, *, head_dim: int = M.head_dim,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose writable payload and BF16 factor views sharing the packed storage.

    Rows contain FP8 bytes or packed FP4 nibbles first, followed by BF16
    factors. Both returned tensors retain the packed row stride; writes to
    either field update the original cache without allocating another pool.
    ``head_dim`` is explicit for reduced-width mathematical reference fixtures;
    device fixtures use the configured model width by default.
    """
    width = head_dim // 2 if fp4 else head_dim
    group = COMPRESSED_CACHE_GROUP if fp4 else WINDOW_CACHE_GROUP
    row_bytes = COMPRESSED_CACHE_BYTES if fp4 else WINDOW_CACHE_BYTES
    if head_dim != M.head_dim:
        row_bytes = width + 2 * (head_dim // group)
    if head_dim <= 0 or head_dim % group:
        raise ValueError("Cache head dimension must contain complete quantization groups")
    if cache.dtype != torch.uint8 or cache.shape[-1] != row_bytes:
        raise ValueError("Packed cache must use the configured byte-row layout")
    payload = cache[..., :width]
    if not fp4:
        payload = payload.view(torch.float8_e4m3fn)
    return payload, cache[..., width:].view(torch.bfloat16)


ROUTED_W2_ZN_FORMAT_VERSION = 1


def pack_w2_zn_panels(panels: torch.Tensor) -> torch.Tensor:
    """Reorder adjacent-column FP4 bytes into K32 x N16 cells for NZ[N, K]."""
    *leading, k, bytes_n = panels.shape
    n = bytes_n * 2
    if k % 128 or n != 160 or panels.dtype != torch.uint8:
        raise ValueError("The down-projection ZN format requires UINT8 K128 x N160 half-packets")
    pairs = panels.reshape(*leading, k // 128, 4, 32, n // 16, 8)
    codes = torch.stack((pairs & 15, pairs >> 4), dim=-1)
    lead = len(leading)
    cells = codes.permute(*range(lead), lead, lead+1, lead+3, lead+4, lead+5, lead+2)
    codes = cells.reshape(*leading, k // 128, 4, n // 16, 512)
    return (codes[..., :256] | (codes[..., 256:] << 4)).reshape(panels.shape)


def unpack_w2_zn_panels(panels: torch.Tensor) -> torch.Tensor:
    """Recover the original adjacent-column FP4 bytes without a floating conversion."""
    *leading, k, bytes_n = panels.shape
    n = bytes_n * 2
    if k % 128 or n != 160 or panels.dtype != torch.uint8:
        raise ValueError("The down-projection ZN format requires UINT8 K128 x N160 half-packets")
    cells = panels.reshape(*leading, k // 128, 4, n // 16, 256)
    codes = torch.cat((cells & 15, cells >> 4), dim=-1).reshape(*leading, k // 128, 4, n // 16, 8, 2, 32)
    lead = len(leading)
    pairs = codes.permute(*range(lead), lead, lead+1, lead+5, lead+2, lead+3, lead+4)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).reshape(panels.shape)


def pack_routed_w2(weight: torch.Tensor, panel_width: int) -> torch.Tensor:
    """Pack routed down-projection weights with the physical panel layout selected by width."""
    panels = pack_fp4_panels(weight, panel_width)
    if panel_width == 160:
        return pack_w2_zn_panels(panels)
    if panel_width == 256:
        return panels
    return _pack_fp4_fractals(panels, panels.shape[-2], panel_width).reshape(panels.shape)


def unpack_routed_w2(panels: torch.Tensor, panel_width: int) -> torch.Tensor:
    """Recover logical down-projection values from physical routed panels."""
    if panel_width == 160:
        return unpack_fp4_panels(unpack_w2_zn_panels(panels))
    if panel_width == 256:
        return unpack_fp4_panels(panels)
    k = panels.shape[-2]
    cells = panels.reshape(*panels.shape[:-2], k // 128, panel_width // 32, 8, 256)
    return unpack_fp4_panels(_unpack_fp4_fractals(cells, k, panel_width))
