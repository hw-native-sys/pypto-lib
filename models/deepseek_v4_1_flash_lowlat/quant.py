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
    DSPARK_SPEC_TOKENS,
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


# (logical first column, panel width, K step). The last panel retains the
# physical padding for a lossless inverse. No Cube job reads it.
_K7_PANELS = ((192, 96, 320), (0, 128, 256), (128, 64, 512), (288, 32, 256))


def _transpose_fp4(x: torch.Tensor) -> torch.Tensor:
    """Transpose the last two axes, moving the nibble pair from N to K."""
    even, odd = x[..., 0::2, :], x[..., 1::2, :]
    lo = (even & 15) | (odd << 4)
    hi = (even >> 4) | (odd & 240)
    return torch.stack((lo, hi), dim=-1).flatten(-2).transpose(-2, -1).contiguous()


def _k7_payload(w13, w2, inverse):
    # Bound the transient transpose buffers even for a 40-layer checkpoint.
    src13 = w13.reshape(-1, 5120 * 320)
    src2 = w2.reshape(-1, 5120 * 160)
    dst13, dst2 = torch.empty_like(src13), torch.empty_like(src2)
    for first in range(0, len(src13), 8):
        bank = slice(first, first + 8)
        up, down = src13[bank], src2[bank]
        n = up.size(0)
        if inverse:
            panels = up.split([width * 5120 for _, width, _ in _K7_PANELS], dim=1)
            chunks = [p.view(n, 80, 2, -1, 32) for p in panels]
            stripes = torch.cat((chunks[1], chunks[2], chunks[0], chunks[3]), dim=3)
            raw = _transpose_fp4(stripes).view(n, 20, 2, 2, 2, 64, 5, 32)
            dst13[bank] = raw.permute(0, 6, 2, 1, 3, 5, 4, 7).reshape(n, -1)
            raw = _transpose_fp4(down.view(n, 32, 5, 160, 32))
            owners = raw.view(n, 32, 320, 80).transpose(1, 2)
            dst2[bank] = owners.reshape(n, 320, 20, 128).transpose(1, 2).reshape(n, -1)
        else:
            lanes = up.view(n, 5, 2, 20, 2, 64, 2, 32).permute(0, 3, 2, 4, 6, 5, 1, 7)
            stripes = _transpose_fp4(lanes.reshape(n, 80, 2, 64, 160))
            panels = [stripes[:, :, :, col : col + width].flatten(1) for col, width, _ in _K7_PANELS]
            dst13[bank] = torch.cat(panels, dim=1)
            owners = down.view(n, 20, 320, 128).transpose(1, 2).reshape(n, 320, 32, 80).transpose(1, 2)
            dst2[bank] = _transpose_fp4(owners.reshape(n, 32, 5, 64, 80)).flatten(1)
    shape = (20, 320, 128) if inverse else (32, 320, 80)
    return dst13.view_as(w13), dst2.view(*w2.shape[:-3], *shape)


def _k7_target(w13: torch.Tensor, w2: torch.Tensor, target: bool | None) -> bool:
    if w13.shape[:-4] != w2.shape[:-3]:
        # The serving ABI flattens Draft W13 but keeps W2 [banks, experts].
        if not target and w2.ndim >= 5 and w2.shape[-4] == 128:
            if w13.shape[:-4] == w2.shape[:-5] + (w2.shape[-5] * 128,):
                return False
        raise ValueError("Mismatched routed weight banks")
    if target is not None:
        return target
    # Draft has 128 experts and an explicit bank axis on W2. Single
    # experts and partial banks can be selected explicitly by the loader.
    return DSPARK_SPEC_TOKENS == 7 and w13.ndim >= 5 and w13.shape[-5] in (384, 40 * 384)


def pack_target_w13_scale(scale: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Reorder each K7 MX_B_NN expert into the scale segments of the W13 records."""
    if scale.shape[-1] != 160 * 640 or scale.element_size() != 1:
        raise ValueError("Expected flattened TP8 MX_B_NN scale banks")
    src = scale.view(torch.uint8).reshape(-1, 160 * 640)
    out = torch.empty_like(src)
    for first in range(0, len(src), 32):
        bank = slice(first, first + 32)
        n = len(src[bank])
        if inverse:
            tiles = out.new_empty(n, 2, 20, 2560)
        else:
            tiles = src[bank].view(n, 5, 2, 4, 2560).transpose(1, 2).reshape(n, 2, 20, 2560)
        offset = 0
        for col, width, step in _K7_PANELS:
            end = offset + width * 320
            columns = slice(col // 16, (col + width) // 16)
            if inverse:
                panel = src[bank, offset:end].view(n, -1, 2, width // 16, step // 2)
                tiles[:, :, columns] = panel.permute(0, 2, 3, 1, 4).flatten(-2)
            else:
                panel = tiles[:, :, columns].unflatten(-1, (-1, step // 2))
                out[bank, offset:end] = panel.permute(0, 3, 1, 2, 4).flatten(1)
            offset = end
        if inverse:
            out[bank] = tiles.view(n, 2, 5, 4, 2560).transpose(1, 2).reshape(n, -1)
    return out.view_as(scale).view(scale.dtype)


def pack_routed_nz(
    w13: torch.Tensor, w2: torch.Tensor, *, target: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack TP8 payloads. K7 Target also needs pack_target_w13_scale on S13.

    W2 scales retain their MX_B_NN order. Draft, K5 and standalone NZ
    operators use the lane-interleaved FP8 expansion layout.
    """
    if w13.dtype != torch.uint8 or w2.dtype != torch.uint8:
        raise TypeError("Expected packed FP4 bytes")
    if w13.shape[-4:] != (5, 2, 2560, 64) or w2.shape[-3:] != (20, 320, 128):
        raise ValueError("Expected TP8 native W13 and W2 panel shapes")
    if _k7_target(w13, w2, target):
        return _k7_payload(w13, w2, inverse=False)
    down = w2.transpose(-3, -2).flatten(-2).unflatten(-1, (32, 80)).transpose(-3, -2)

    def pack(weight, rows):
        return weight.reshape(-1, rows, weight.shape[-1] // 16, 16).transpose(1, 2).contiguous().view(weight.shape)

    return pack(w13, 128), pack(down, 160)


def unpack_routed_nz(
    w13: torch.Tensor, w2: torch.Tensor, *, target: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover native TP8 weight panels for the Torch reference."""
    if _k7_target(w13, w2, target):
        return _k7_payload(w13, w2, inverse=True)

    def unpack(weight, rows):
        return weight.reshape(-1, weight.shape[-1] // 16, rows, 16).transpose(1, 2).contiguous().view(weight.shape)

    down = unpack(w2, 160).transpose(-3, -2).flatten(-2)
    return unpack(w13, 128), down.unflatten(-1, (20, 128)).transpose(-3, -2).contiguous()


def interleave_w13(w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    """Place matching gate and up strips next to each other in each 128-column panel."""
    strips = [w.unflatten(-1, (-1, ROUTED_INTER_TILE)) for w in (w1, w3)]
    return torch.cat(strips, dim=-1).flatten(-2)


def split_w13(w13: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    panels = w13.unflatten(-1, (-1, ROUTED_W13_N_TILE))
    gate, up = panels.chunk(2, dim=-1)
    return gate.flatten(-2), up.flatten(-2)


def pack_fp4_w13_lanes(w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    """Pack interleaved W13 panels with each AIV lane's K128 strips contiguous."""
    panels = pack_fp4_panels(interleave_w13(w1, w3), ROUTED_W13_N_TILE)
    strips = panels.unflatten(-2, (-1, 2, ROUTED_W13_K_TILE // 2))
    return strips.transpose(-4, -3).flatten(-3, -2).contiguous()


def unpack_fp4_w13_lanes(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover logical gate and up matrices from [..., panel, lane, K/2, bytes]."""
    strips = weight.unflatten(-2, (-1, ROUTED_W13_K_TILE // 2))
    panels = strips.transpose(-4, -3).flatten(-4, -2)
    return split_w13(unpack_fp4_panels(panels))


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


def pack_target_gate_nz(weight: torch.Tensor) -> torch.Tensor:
    """Keep the dense Gate ABI required by the external compile harness."""
    if weight.dtype != torch.bfloat16 or weight.shape[-1] != 5120 or weight.shape[-2] % 32:
        raise ValueError("Expected BF16 gate rows with a K=5120 axis and 32-row panels")
    return weight.contiguous()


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
