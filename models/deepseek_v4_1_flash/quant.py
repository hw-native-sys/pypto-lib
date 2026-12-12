# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 device and host quantization, checkpoint layouts, and weight fixtures."""

from collections.abc import Callable

import torch
import pypto.language as pl

from config import (
    FLASH as M,
    BLOCK_SIZE, WINDOW_CACHE_GROUP, COMPRESSED_CACHE_GROUP,
)


# model config
MX_GROUP = M.weight_block_size[0]

# tiling
QUANT_K_TILE = 256
QUANT_SCALE_TILE = QUANT_K_TILE // 32


FP4_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

# FP4 E2M1 nibble values encoded as FP8 E4M3FN bytes. The device kernel
# gathers two adjacent FP8 bytes from this table for every packed input byte.
FP4_E4M3_CODES = torch.tensor(
    [0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
     0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC],
    dtype=torch.int16,
)


@pl.jit.inline
def fp4_e4m3_lut():
    """Map packed FP4 nibbles to exact FP8 carrier bits."""
    codes = pl.tile.arange(0, [1, 16], dtype=pl.INT32)
    magnitude = pl.ands(codes, 7)
    values = pl.add(pl.shls(magnitude, 2), 48)
    values = pl.tile.select(pl.tile.cmps(magnitude, 0, cmp_type=0), 0, values)
    values = pl.tile.select(pl.tile.cmps(magnitude, 1, cmp_type=0), 48, values)
    values = pl.or_(values, pl.shls(pl.ands(codes, 8), 4))
    return pl.cast(values, pl.INT16)


@pl.jit.inline(auto_scope=False)
def quantize_bf16_to_mxfp8(
    x: pl.Tensor,
    t0: pl.Scalar[pl.INT32],
    k0: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INT32],
    m_tile: pl.constexpr,
):
    """Quantize BF16 activation tiles to OCP E4M3FN and packed E8M0 scales."""
    source = pl.load(x, [t0, k0], [m_tile, QUANT_K_TILE], valid_shape=[rows, QUANT_K_TILE])
    source = pl.fillpad(source, pad_value=pl.PadValue.zero)
    source = pl.set_validshape(source, m_tile, QUANT_K_TILE)
    source_fp32 = pl.cast(source, pl.FP32)
    groups = pl.reshape(source_fp32, [m_tile * (QUANT_K_TILE // 32), 32])
    reduce_tmp = pl.create_tile([m_tile * (QUANT_K_TILE // 32), 32], dtype=pl.FP32)
    magnitude = pl.abs(groups)
    maximum = pl.row_max(magnitude, tmp_tile=reduce_tmp)
    bits = pl.reinterpret_view(maximum, pl.INT32)
    biased_exponent = pl.shrs(bits, 23)
    scale_exponent = pl.sub(biased_exponent, 8)
    exponent = pl.maximum(scale_exponent, 0)
    # Scale code zero has a zero reciprocal.
    negative_exponent = pl.mul(exponent, -1)
    reciprocal_exponent = pl.add(negative_exponent, 254)
    nonzero_exponent = pl.minimum(exponent, 1)
    reciprocal_code = pl.mul(reciprocal_exponent, nonzero_exponent)
    reciprocal_bits = pl.shls(reciprocal_code, 23)
    reciprocal = pl.reinterpret_view(reciprocal_bits, pl.FP32)
    normalized = pl.row_expand_mul(groups, reciprocal)
    normalized = pl.maximum(normalized, -448.0)
    normalized = pl.minimum(normalized, 448.0)
    payload_fp8 = pl.cast(normalized, pl.FP8E4M3FN, mode="rint")
    payload = pl.reshape(payload_fp8, [m_tile, QUANT_K_TILE])
    sign_bit = pl.shrs(exponent, 7)
    sign_offset = pl.mul(sign_bit, 256)
    signed = pl.sub(exponent, sign_offset)
    signed_codes = pl.cast(signed, pl.INT8)
    codes = pl.reinterpret_view(signed_codes, pl.UINT8)
    flat = pl.reshape(codes, [1, m_tile * (QUANT_K_TILE // 32)])
    pack_tmp = pl.create_tile([1, 96], dtype=pl.UINT8)
    packed = pl.tmov_x2zz(flat, pack_tmp, group_axis=1, dst_rows=m_tile, dst_cols=QUANT_SCALE_TILE)
    packed_scale = pl.reinterpret_view(packed, pl.FP8E8M0)
    return payload, packed_scale


def decode_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """Decode UE8M0 storage codes into FP32 powers of two."""
    codes = scale.contiguous().view(torch.uint8)
    return torch.exp2(codes.to(torch.float32) - 127.0)


def encode_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """Encode positive FP32 powers of two as UE8M0 storage codes."""
    exponent = torch.round(torch.log2(scale.float())).clamp(-127, 128)
    return (exponent + 127).to(torch.uint8)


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


def unpack_bf16_nz(weight: torch.Tensor) -> torch.Tensor:
    """Restore NZ BF16 bytes to logical [..., K, N] weights."""
    *leading, k, n = weight.shape
    blocked = weight.reshape(*leading, n // 16, k // 16, 16, 16)
    return blocked.movedim(-4, -2).contiguous().reshape(weight.shape)


def pack_mx_b_scale(scale: torch.Tensor) -> torch.Tensor:
    """Pack logical ``[..., K/32, N]`` scales into the MX_B_NN physical order."""
    *leading, k_groups, output_dim = scale.shape
    if k_groups % 2 or output_dim % 16:
        raise ValueError("MX_B_NN requires an even K-group count and an output dimension divisible by 16")
    packed = scale.reshape(*leading, k_groups // 2, 2, output_dim // 16, 16)
    leading_axes = list(range(len(leading)))
    packed = packed.permute(*leading_axes, len(leading) + 2, len(leading), len(leading) + 3, len(leading) + 1)
    return packed.contiguous().reshape(*leading, k_groups, output_dim)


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


def _nearest_fp4_indices(values: torch.Tensor, *, round_to_even: bool = False) -> torch.Tensor:
    table = FP4_VALUES[:8].to(values.device)
    magnitude = values.abs().unsqueeze(-1)
    if round_to_even:
        if torch.any(magnitude > table[-1]):
            order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=values.device)
            selected = (magnitude - table[order]).abs().argmin(dim=-1)
            index = order[selected].to(torch.uint8)
        else:
            boundaries = (table[:-1] + table[1:]) * 0.5
            absolute = magnitude.squeeze(-1)
            index = torch.bucketize(absolute, boundaries, out_int32=True).clamp_max(7)
            midpoint = boundaries[index.clamp_max(6)]
            ties = (absolute == midpoint) & ((index & 1) != 0)
            index = (index + ties).to(torch.uint8)
            index.masked_fill_(~torch.isfinite(absolute), 0)
    else:
        boundaries = (table[:-1] + table[1:]) * 0.5
        absolute = magnitude.squeeze(-1)
        if torch.any(absolute > table[-1]):
            index = (magnitude - table).abs().argmin(dim=-1).to(torch.uint8)
        else:
            index = torch.bucketize(absolute, boundaries, out_int32=True).to(torch.uint8)
            index.masked_fill_(~torch.isfinite(absolute), 0)
    return index | (torch.signbit(values).to(torch.uint8) << 3)


def _pack_fp4(indices: torch.Tensor) -> torch.Tensor:
    if indices.shape[-1] % 2:
        raise ValueError("packed FP4 requires an even logical last dimension")
    pairs = indices.unflatten(-1, (-1, 2))
    return pairs[..., 0] | (pairs[..., 1] << 4)


def _unpack_fp4(payload: torch.Tensor) -> torch.Tensor:
    packed = payload.contiguous().view(torch.uint8)
    indices = torch.stack((packed & 0x0F, (packed >> 4) & 0x0F), dim=-1).flatten(-2)
    return FP4_VALUES.to(payload.device)[indices.to(torch.long)]


def golden_index_query_fp4(value: torch.Tensor) -> torch.Tensor:
    """Cast BF16 RoPE results to E2M1 with the same G32 UE8M0 recipe as index K."""
    payload, scale = quantize_mxfp4_cache(value.bfloat16(), 32, "e8m0", round_to_even=True)
    return dequantize_mxfp4_cache(payload, scale, 32, "e8m0")


def quantize_mxfp4_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize output-major ``[..., N, K]`` weights to checkpoint MXFP4 carriers."""
    if weight.shape[-1] % MX_GROUP:
        raise ValueError("MXFP4 weights require K divisible by 32")
    grouped = weight.float().unflatten(-1, (-1, MX_GROUP))
    amax = grouped.abs().amax(dim=-1)
    exponent = torch.ceil(torch.log2((amax / 6.0).clamp_min(2.0**-127)))
    scale = torch.exp2(exponent.clamp(-127, 128))
    normalized = (grouped / scale.unsqueeze(-1)).clamp(-6.0, 6.0)
    payload = _pack_fp4(_nearest_fp4_indices(normalized).flatten(-2))
    return payload, encode_e8m0(scale)


def quantize_mxfp8_cache(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last dimension to E4M3 payload and group-32 UE8M0 scales."""
    if value.shape[-1] % MX_GROUP:
        raise ValueError("MXFP8 cache width must be divisible by 32")
    grouped = value.float().unflatten(-1, (-1, MX_GROUP))
    amax = grouped.abs().amax(dim=-1).clamp_min(1e-4)
    raw_scale = amax * (1.0 / 448.0)
    # Round positive FP32 scales upward to powers of two.
    scale_bits = (raw_scale.view(torch.int32) + 0x007FFFFF) & -0x00800000
    scale = scale_bits.view(torch.float32)
    payload = (grouped / scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    return payload.flatten(-2).to(torch.float8_e4m3fn), (scale_bits >> 23).to(torch.uint8).view(torch.float8_e8m0fnu)


def dequantize_mxfp8_cache(payload: torch.Tensor, scale_codes: torch.Tensor) -> torch.Tensor:
    """Decode an MXFP8 cache tensor whose groups lie on the last dimension."""
    scales = scale_codes.float().repeat_interleave(MX_GROUP, dim=-1)
    return payload.float() * scales


def quantize_mxfp4_cache(
    value: torch.Tensor, group_size: int, scale_format: str, *, round_to_even: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last dimension to packed E2M1 with E4M3 or E8M0 scales."""
    if value.shape[-1] % group_size:
        raise ValueError(f"MXFP4 cache width must be divisible by {group_size}")
    grouped = value.float().unflatten(-1, (-1, group_size))
    amax = grouped.abs().amax(dim=-1)
    floor = 2.0**-126 if round_to_even and scale_format == "e8m0" else 2.0**-9
    raw_scale = (amax / 6.0).clamp_min(floor)
    if scale_format == "e8m0":
        exponent = torch.ceil(torch.log2(raw_scale)).clamp(-127, 128)
        scale_value = torch.exp2(exponent)
        stored_scale = encode_e8m0(scale_value)
    elif scale_format == "e4m3":
        stored_scale = raw_scale.clamp(max=448.0).to(torch.float8_e4m3fn)
        scale_value = stored_scale.float()
    else:
        raise ValueError(f"unsupported MXFP4 cache scale format {scale_format!r}")
    normalized = (grouped / scale_value.unsqueeze(-1)).clamp(-6.0, 6.0)
    payload = _pack_fp4(_nearest_fp4_indices(normalized, round_to_even=round_to_even).flatten(-2))
    return payload, stored_scale


def generate_quantized_cache(shape, quantize, *, generator=None, input_dtype=None, page_gain=None):
    """Generate and quantize random cache pages in bounded host batches."""
    payload = scales = None
    for begin in range(0, shape[0], 32):
        end = min(begin + 32, shape[0])
        values = torch.randn(end - begin, *shape[1:], generator=generator)
        if page_gain is not None:
            values *= page_gain[begin:end].reshape(-1, *([1] * (len(shape) - 1)))
        if input_dtype is not None:
            values = values.to(input_dtype)
        chunk_payload, chunk_scales = quantize(values)
        if payload is None:
            payload = torch.empty((shape[0], *chunk_payload.shape[1:]), dtype=chunk_payload.dtype)
            scales = torch.empty((shape[0], *chunk_scales.shape[1:]), dtype=chunk_scales.dtype)
        payload[begin:end] = chunk_payload
        scales[begin:end] = chunk_scales
    if payload is None:
        raise ValueError("cache must contain at least one page")
    return payload, scales


def dequantize_mxfp4_cache(
    payload: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    scale_format: str,
) -> torch.Tensor:
    """Decode a packed E2M1 cache tensor with last-dimension MX groups."""
    if scale_format == "e8m0":
        scale_value = decode_e8m0(scale)
    elif scale_format == "e4m3":
        scale_value = scale.float()
    else:
        raise ValueError(f"unsupported MXFP4 cache scale format {scale_format!r}")
    scales = scale_value.repeat_interleave(group_size, dim=-1)
    return _unpack_fp4(payload) * scales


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


def quantize_mxfp8_upward_reference(value):
    """Independent translation of official kernel.py act_quant_kernel, group size 32."""
    groups = value.float().unflatten(-1, (-1, MX_GROUP))
    maximum = groups.abs().amax(-1).clamp_min(1e-4)
    exponent = torch.ceil(torch.log2(maximum * (1.0 / 448.0)))
    scale = torch.pow(2.0, exponent)
    payload = (groups / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).flatten(-2)
    return payload, (exponent + 127).to(torch.uint8)


def quantize_grouped_mxfp8_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize grouped fixtures into NZ bytes with logical [..., G, K, N] shape."""
    payload, scale = _quantize_mxfp8_activation(weight)
    payload = payload.flatten(-2).transpose(-1, -2).contiguous()
    codes = encode_e8m0(scale).transpose(-1, -2).contiguous()
    return pack_fp8_nz(payload), pack_mx_b_scale(codes).view(torch.float8_e8m0fnu)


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


def unpack_mx_a_scale(scale: torch.Tensor) -> torch.Tensor:
    m, groups = scale.shape
    return scale.reshape(m // 16, groups // 2, 16, 2).permute(0, 2, 1, 3).contiguous().reshape(m, groups)


def mxfp8_upward_exponent(maximum: torch.Tensor) -> torch.Tensor:
    """Round an FP32 group maximum up to the exponent used by FlashMLA."""
    ratio = maximum.float().clamp_min(1e-4) * (1.0 / FP8_E4M3_MAX)
    # Preserve a one-ULP excess above a power of two through log2 and ceil.
    return torch.ceil(torch.log2(ratio.double())).to(torch.int32)


def quantize_mxfp8_upward_e8m0(
    x: torch.Tensor
):
    """Match the released group-32 MXFP8 quantization and upward scale."""
    value = x.float()
    groups = value.reshape(*value.shape[:-1], -1, MX_GROUP)
    scale_exponent = mxfp8_upward_exponent(groups.abs().amax(dim=-1))
    scale = torch.exp2(scale_exponent).float()
    payload = (
        (groups / scale.unsqueeze(-1))
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape_as(value)
    )
    codes = (scale_exponent + 127).to(torch.uint8)
    return payload, codes


def generate_mxfp8_weight_kn(out: int, inn: int, dequant_std: float, *, chan_cv: float = 0.5, seed: int = 0):
    """Generate MXFP8 weights in the device K-N layout with packed E8M0 scales."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(out, inn, generator=g) * torch.exp(chan_cv * torch.randn(out, 1, generator=g))
    groups = raw.reshape(out, inn // MX_GROUP, MX_GROUP)
    codes = _ocp_e8m0_codes_from_amax(groups.abs().amax(-1))
    scale = decode_e8m0(codes)
    quantized = (groups / scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    data_kn = quantized.reshape(out, inn).transpose(0, 1).contiguous()
    codes_kn = codes.transpose(0, 1).contiguous()
    decoded = data_kn.float() * decode_e8m0(codes_kn).repeat_interleave(MX_GROUP, dim=0)
    gain = dequant_std / decoded.float().std().clamp_min(1e-8)
    shift = int(torch.round(torch.log2(gain)).item())
    codes_kn = (codes_kn.to(torch.int32) + shift).clamp(0, 255).to(torch.uint8)
    scale_e8m0 = pack_mx_b_scale(codes_kn).contiguous()
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None:
        scale_e8m0 = scale_e8m0.view(e8m0)
    return data_kn, scale_e8m0


def unpack_mx_scale_codes(scale: torch.Tensor, *, side: str = "a") -> torch.Tensor:
    """Recover logical E8M0 codes from an A-ZZ/B-NN physical scale backing."""
    codes = scale.contiguous().view(torch.uint8)
    if side == "a":
        return unpack_mx_a_scale(codes)
    if side == "b":
        return unpack_mx_b_scale(codes)
    raise ValueError(f"side must be 'a' or 'b', got {side!r}")


def pack_mxfp4_weight_tiles(
    packed_weight_fp4: torch.Tensor, k_tile: int, n_tile: int
) -> torch.Tensor:
    """Reorder checkpoint [N, K/2] bytes into Cube FP4 tiles."""
    payload = packed_weight_fp4.contiguous().view(torch.uint8)
    *lead, n, half_k = payload.shape
    k = 2 * half_k
    matrices = payload.reshape(-1, n, half_k)
    packed_rows = k * n // n_tile
    packed_cols = n_tile // 2
    result = torch.empty(
        [matrices.shape[0], packed_rows, packed_cols], dtype=torch.uint8
    )
    for index, matrix in enumerate(matrices):
        if k % k_tile or n % n_tile or k_tile % 2 or n_tile % 2:
            raise ValueError("MXFP4 tile dimensions must divide K/N and be even")
        blocked = matrix.reshape(n // n_tile, n_tile, k // k_tile, k_tile // 2)
        blocked = blocked.permute(0, 2, 3, 1)
        even, odd = blocked[..., 0::2], blocked[..., 1::2]
        low = (even & 0x0F) | ((odd & 0x0F) << 4)
        high = (even >> 4) | (odd & 0xF0)
        packed = torch.stack((low, high), dim=-2)
        result[index] = packed.reshape(packed_rows, packed_cols)
    return result.reshape(*lead, packed_rows, packed_cols)


def unpack_mxfp4_weight_tiles(
    packed: torch.Tensor, k: int, n: int, k_tile: int, n_tile: int
) -> torch.Tensor:
    """Decode Cube FP4 tiles to an FP8 [K, N] reference matrix."""
    *lead, tile_rows, lane_bytes = packed.shape
    k_blocks = k // k_tile
    n_blocks = n // n_tile
    if tile_rows != n_blocks * k_blocks * 2 or lane_bytes != k_tile * n_tile // 4:
        raise ValueError("MXFP4 tile payload does not match requested matrix")
    payloads = packed.contiguous().view(torch.uint8).reshape(-1, tile_rows, lane_bytes)
    output = torch.empty(payloads.shape[0], k, n, dtype=torch.float8_e4m3fn)
    for batch in range(payloads.shape[0]):
        lane_shape = (n_blocks, k_blocks, 2, k_tile // 2, n_tile // 2)
        lane_bytes_view = payloads[batch].reshape(lane_shape)
        low = lane_bytes_view & 0x0F
        high = lane_bytes_view >> 4
        lanes = torch.stack((low, high), dim=-1)
        blocked = lanes.reshape(n_blocks, k_blocks, k_tile, n_tile)
        nibbles_kn = blocked.permute(1, 2, 0, 3).reshape(k, n)
        codes = FP4_E4M3_CODES.to(torch.uint8)[nibbles_kn.to(torch.long)]
        output[batch] = codes.view(torch.float8_e4m3fn)
    return output.reshape(*lead, k, n)


def pack_quantized_cache(payload: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Pack FP8/UE8M0 or paired FP4/E4M3 rows without padding in GM."""
    fp4 = payload.dtype == torch.uint8
    group_bytes = COMPRESSED_CACHE_GROUP // 2 if fp4 else WINDOW_CACHE_GROUP
    dtype = torch.float8_e4m3fn if fp4 else torch.float8_e8m0fnu
    if payload.dtype not in (torch.uint8, torch.float8_e4m3fn) or payload.shape[-1] % group_bytes:
        raise ValueError("Invalid packed KV payload")
    if scales.dtype != dtype or scales.shape != (*payload.shape[:-1], payload.shape[-1] // group_bytes):
        raise ValueError("Incorrect KV scale format or group count")
    return torch.cat((payload.view(torch.uint8), scales.view(torch.uint8)), dim=-1)


def unpack_quantized_cache(
    cache: torch.Tensor, fp4: bool, *, head_dim: int = M.head_dim,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return writable payload and scale views into one native cache pool."""
    width = head_dim // 2 if fp4 else head_dim
    group = COMPRESSED_CACHE_GROUP if fp4 else WINDOW_CACHE_GROUP
    if head_dim <= 0 or head_dim % group:
        raise ValueError("Cache head dimension must contain complete quantization groups")
    if cache.dtype != torch.uint8 or cache.shape[-1] != width + head_dim // group:
        raise ValueError("Packed cache must use the configured byte-row layout")
    if fp4:
        return cache[..., :width], cache[..., width:].view(torch.float8_e4m3fn)
    return cache[..., :width].view(torch.float8_e4m3fn), cache[..., width:].view(torch.float8_e8m0fnu)


def pack_fused_index_cache(payload: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Pack complete index-cache pages as ``[page DATA | page SF]`` bytes."""
    if payload.dtype != torch.uint8 or scale.element_size() != 1:
        raise ValueError("Index cache payload and scale must use byte-sized storage")
    if payload.ndim < 3 or scale.ndim != payload.ndim:
        raise ValueError("Index cache payload and scale must have matching page dimensions")
    if payload.shape[-2:] != (1, 64) or scale.shape[-2:] != (1, 4):
        raise ValueError("Index cache rows must contain 64 DATA bytes and 4 SF bytes")
    if payload.shape[:-2] != scale.shape[:-2]:
        raise ValueError("Index cache payload and scale must have identical leading shapes")
    page_rows = payload.shape[-3]
    if page_rows <= 0:
        raise ValueError("Index cache pages must contain at least one row")
    leading = payload.shape[:-3]
    payload_page = payload.contiguous().reshape(*leading, page_rows * 64)
    scale_page = scale.contiguous().view(torch.uint8).reshape(*leading, page_rows * 4)
    fused = torch.cat((payload_page, scale_page), dim=-1)
    return fused.contiguous().reshape(*leading, page_rows, 1, 68)


def unpack_fused_index_cache(fused: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return UINT8 DATA/SF views from complete ``[page DATA | page SF]`` pages."""
    if fused.dtype != torch.uint8 or fused.ndim < 3 or fused.shape[-2:] != (1, 68):
        raise ValueError("Fused index cache rows must contain 68 UINT8 bytes")
    page_rows = fused.shape[-3]
    if page_rows <= 0:
        raise ValueError("Fused index cache pages must contain at least one row")
    leading = fused.shape[:-3]
    flat = fused.contiguous().reshape(*leading, page_rows * 68)
    payload = flat[..., :page_rows * 64].reshape(*leading, page_rows, 1, 64)
    scale = flat[..., page_rows * 64:].reshape(*leading, page_rows, 1, 4)
    return payload, scale


def fused_index_cache_compare(payload_compare, scale_compare):
    """Compare fused index-cache DATA and SF with their independent gates."""

    def compare(actual, expected, **kwargs):
        actual_payload, actual_scale = unpack_fused_index_cache(actual)
        expected_payload, expected_scale = unpack_fused_index_cache(expected)
        payload_ok, payload_detail = payload_compare(actual_payload, expected_payload, **kwargs)
        actual_scale_bf16 = actual_scale.to(torch.bfloat16)
        expected_scale_bf16 = expected_scale.to(torch.bfloat16)
        scale_ok, scale_detail = scale_compare(actual_scale_bf16, expected_scale_bf16, **kwargs)
        return payload_ok and scale_ok, "\n".join(filter(None, (payload_detail, scale_detail)))

    return compare


def mapped_fp4_cache_compare(
    mapping_name: str,
    *,
    mapping_shape: tuple[int, ...],
    block_size: int,
    pool_name: str,
    leading_rank_axis: bool = False,
    max_error_ratio: float = 0.005,
    allow_signed_zero: bool = False,
):
    """Bound sparse E2M1 changes after floating-point model computation.

    The existing mapped comparator keeps every unwritten byte exact and bounds
    differing written bytes by the declared ratio. A second, unconditional gate
    rejects sign changes or a jump over more than one magnitude level in either
    nibble. Callers can opt into treating both encodings of zero as equal for
    the sign check. This is an end-to-end numerical policy,
    not an exact quantizer test or a proof of a floating-point error bound.
    """
    from golden import mapped_pool_ratio_allclose

    mapped = mapped_pool_ratio_allclose(
        mapping_name, mapping_shape=mapping_shape, block_size=block_size,
        leading_rank_axis=leading_rank_axis, pool_name=pool_name,
        atol=0.0, rtol=0.0, max_error_ratio=max_error_ratio,
    )

    def compare(actual, expected, **kwargs):
        if actual.dtype != torch.uint8 or expected.dtype != torch.uint8:
            return False, f"{pool_name}: packed E2M1 payload must have UINT8 storage"
        ok, detail = mapped(actual, expected, **kwargs)
        if not ok:
            return False, detail
        a = actual.detach().cpu().to(torch.int16)
        e = expected.detach().cpu().to(torch.int16)
        sign_bits = torch.bitwise_and(torch.bitwise_xor(a, e), 0x88)
        sign_changed = sign_bits != 0
        if bool(sign_changed.any()):
            changes = sign_bits[sign_changed]
            if allow_signed_zero:
                magnitude = a[sign_changed] | e[sign_changed]
                low_changed = ((changes & 0x08) != 0) & ((magnitude & 0x07) != 0)
                high_changed = ((changes & 0x80) != 0) & ((magnitude & 0x70) != 0)
                changes = low_changed | high_changed
            count = int(torch.count_nonzero(changes))
            if count:
                positions = sign_changed.nonzero()[changes != 0][:4]
                examples = []
                for position in positions.tolist():
                    coordinate = tuple(position)
                    actual_byte = int(a[coordinate])
                    expected_byte = int(e[coordinate])
                    examples.append(f"{coordinate} actual=0x{actual_byte:02x} golden=0x{expected_byte:02x}")
                return False, f"{pool_name}: E2M1 sign changed in {count} byte(s): " + "; ".join(examples)
        low_distance = ((a & 7) - (e & 7)).abs()
        high_distance = (((a >> 4) & 7) - ((e >> 4) & 7)).abs()
        invalid = (low_distance > 1) | (high_distance > 1)
        if bool(invalid.any()):
            return False, f"{pool_name}: E2M1 magnitude skips a level in {int(invalid.sum())} byte(s)"
        return True, ""

    return compare

def _copy_cache_rows(destination: torch.Tensor, source: torch.Tensor, rows: torch.Tensor) -> None:
    destination_rows = destination.flatten(0, 1).view(torch.uint8)
    source_rows = source.contiguous().view(torch.uint8).reshape_as(destination_rows[rows])
    destination_rows[rows] = source_rows


def _publish_quantized_cache(
    payload: torch.Tensor,
    scale: torch.Tensor,
    values: torch.Tensor,
    slots: torch.Tensor,
    quantize: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize and replace only mapped rows in a packed cache pair."""
    updated_payload = payload.clone()
    updated_scale = scale.clone()
    valid = slots >= 0
    rows = slots[valid].to(torch.int64)
    if rows.numel():
        row_payload, row_scale = quantize(values[valid])
        _copy_cache_rows(updated_payload, row_payload, rows)
        _copy_cache_rows(updated_scale, row_scale, rows)
    return updated_payload, updated_scale


def decode_window_cache_compare(tokens: int) -> Callable:
    """Accept equivalent payload/scale encodings on written rows and preserve unwritten bytes."""
    from golden import ratio_allclose
    from golden.validation import _mapped_pool_compare

    compare_values = ratio_allclose(atol=2 ** -9, rtol=2 ** -3, max_error_ratio=1e-4)

    def compare_written_rows(actual, expected, **kwargs):
        actual_values = dequantize_mxfp8_cache(*unpack_quantized_cache(actual, False))
        expected_values = dequantize_mxfp8_cache(*unpack_quantized_cache(expected, False))
        return compare_values(actual_values, expected_values, **kwargs)

    return _mapped_pool_compare(
        "window_slots",
        mapping_shape=(tokens,),
        block_size=BLOCK_SIZE,
        leading_rank_axis=False,
        pool_name="window cache",
        mapped_compare=compare_written_rows,
        comparator_name="decode_window_cache_compare",
    )


def packed_cache_compare(payload_compare, scale_compare, *, fp4: bool):
    """Compare explicit packed fields with independent numerical and mapped-row gates."""

    def compare(actual, expected, **kwargs):
        actual_payload, actual_scale = unpack_quantized_cache(actual, fp4)
        expected_payload, expected_scale = unpack_quantized_cache(expected, fp4)
        payload_ok, payload_detail = payload_compare(actual_payload, expected_payload, **kwargs)
        scale_ok, scale_detail = scale_compare(actual_scale.to(torch.bfloat16), expected_scale.to(torch.bfloat16), **kwargs)
        return payload_ok and scale_ok, "\n".join(filter(None, (payload_detail, scale_detail)))
    return compare


def pack_o_projection_weight(weight_nt: torch.Tensor, codes_nt: torch.Tensor):
    """Bind E4M3 [..., N, K] with checkpoint bytes or already packed K-major INT16 pairs."""
    if weight_nt.ndim < 2 or weight_nt.dtype != torch.float8_e4m3fn or weight_nt.shape[-1] % 64:
        raise ValueError("expected an E4M3 [..., N, K] weight with K divisible by 64")
    *leading, n, k = weight_nt.shape
    if codes_nt.dtype == torch.int16:
        if codes_nt.shape != (*leading, k // 64, n):
            raise ValueError("expected K-major scale pairs in [..., K/64, N] order")
        return weight_nt.contiguous(), codes_nt.contiguous()
    if codes_nt.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)):
        raise ValueError("expected byte-sized MX32 scale codes or packed INT16 pairs")
    if codes_nt.shape != (*leading, n, k // 32):
        raise ValueError("expected one scale byte per 32 consecutive K elements")
    codes = codes_nt.contiguous()
    if codes.storage_offset() % 2:
        codes = codes.clone()
    pairs = codes.view(torch.int16)
    return weight_nt.contiguous(), pairs.transpose(-2, -1).contiguous()


def quantize_o_projection_weight(weight: torch.Tensor):
    """Quantize an unblocked O weight directly to NT payload and K-major scale pairs."""
    return pack_o_projection_weight(*quantize_mxfp8_upward_reference(weight))
