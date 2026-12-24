# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Use the V4.1 quantization ABI with the native index-query reference."""

import torch

from models.deepseek_v4_1_flash.quant import (
    FP4_VALUES,
    MX_GROUP as MX_GROUP,
    QUANT_K_TILE as QUANT_K_TILE,
    _publish_quantized_cache as _publish_quantized_cache,
    _quantize_mxfp8_activation as _quantize_mxfp8_activation,
    decode_e8m0 as decode_e8m0,
    decode_window_cache_compare as decode_window_cache_compare,
    dequantize_mxfp4_cache as dequantize_mxfp4_cache,
    dequantize_mxfp8_cache as dequantize_mxfp8_cache,
    encode_e8m0 as encode_e8m0,
    generate_mxfp8_weight_kn as generate_mxfp8_weight_kn,
    generate_quantized_cache as generate_quantized_cache,
    mxfp8_upward_exponent as mxfp8_upward_exponent,
    pack_bf16_nz as pack_bf16_nz,
    pack_fp8_nz as pack_fp8_nz,
    pack_mx_a_scale as pack_mx_a_scale,
    pack_mx_b_scale as pack_mx_b_scale,
    pack_mxfp4_weight_tiles as pack_mxfp4_weight_tiles,
    pack_o_projection_weight as pack_o_projection_weight,
    pack_quantized_cache as pack_quantized_cache,
    packed_cache_compare as packed_cache_compare,
    quantize_bf16_to_mxfp8 as quantize_bf16_to_mxfp8,
    quantize_mxfp4_cache as quantize_mxfp4_cache,
    quantize_mxfp4_weight as quantize_mxfp4_weight,
    quantize_mxfp8_cache as quantize_mxfp8_cache,
    quantize_mxfp8_upward_e8m0 as quantize_mxfp8_upward_e8m0,
    quantize_mxfp8_upward_reference as quantize_mxfp8_upward_reference,
    quantize_o_projection_weight as quantize_o_projection_weight,
    unpack_bf16_nz as unpack_bf16_nz,
    unpack_fp8_nz as unpack_fp8_nz,
    unpack_mx_a_scale as unpack_mx_a_scale,
    unpack_mx_b_scale as unpack_mx_b_scale,
    unpack_mx_scale_codes as unpack_mx_scale_codes,
    unpack_mxfp4_weight_tiles as unpack_mxfp4_weight_tiles,
    unpack_quantized_cache as unpack_quantized_cache,
)


def golden_index_query_fp4(value: torch.Tensor) -> torch.Tensor:
    """Round FP32 query groups to E2M1, with midpoint ties away from zero."""
    grouped = value.float().unflatten(-1, (-1, 32))
    maximum = grouped.abs().amax(dim=-1, keepdim=True)
    raw_scale = (maximum / 6.0).clamp_min(2.0**-126)
    scale = torch.exp2(torch.ceil(torch.log2(raw_scale)))
    normalized = grouped / scale
    levels = FP4_VALUES[:8].to(value.device)
    boundaries = (levels[:-1] + levels[1:]) * 0.5
    indices = torch.bucketize(normalized.abs().contiguous(), boundaries, right=True)
    rounded = torch.copysign(levels[indices], normalized) * scale
    return rounded.flatten(-2)
