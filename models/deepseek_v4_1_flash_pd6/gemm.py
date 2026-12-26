# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Use shared projections and retain the A5 group-aligned reference."""

import torch

from models.deepseek_v4_1_flash import gemm as shared

from quant import MX_GROUP, _quantize_mxfp8_activation, decode_e8m0, unpack_mx_b_scale
from models.deepseek_v4_1_flash.gemm import (
    MX_M_TILE as MX_M_TILE,
    MX_K_TILE as MX_K_TILE,
    gemm_bf16_to_bf16 as gemm_bf16_to_bf16,
    golden_mxfp8_linear_grouped_sum as golden_mxfp8_linear_grouped_sum,
)


def _golden_a5_mx_group_dot(left, right):
    """Approximate A5 MXFP8 product alignment before the group-32 FP32 accumulation."""
    # A5 cancellation probes resolve 19 significant bits per 16-product half.
    # Both halves share their MX scales, so align before applying those scales.
    products = (left[:, None, :] * right.T.contiguous()).unflatten(-1, (2, MX_GROUP // 2))
    exponent = torch.frexp(products.abs().amax(dim=-1, keepdim=True))[1]
    step = torch.exp2(exponent.float() - 19)
    return ((products / step).trunc() * step).sum(dim=(-1, -2))


def golden_gemm_bf16_via_mxfp8_to_bf16_sequential(
    x, weight, packed_scale, *, scale_alg=0, quantized_input=None, align_products=False,
):
    """Use the shared MX reference unless the A5 fixture requires product alignment."""
    if not align_products:
        return shared.golden_gemm_bf16_via_mxfp8_to_bf16_sequential(
            x, weight, packed_scale, scale_alg=scale_alg, quantized_input=quantized_input,
        )
    if quantized_input is None:
        grouped, scale_a = _quantize_mxfp8_activation(x, scale_alg=scale_alg)
        payload = grouped.flatten(-2)
    else:
        payload, codes = quantized_input
        scale_a = decode_e8m0(codes)
    scale_b = decode_e8m0(unpack_mx_b_scale(packed_scale))
    return _golden_mx_aligned(payload.float(), scale_a, weight.float(), scale_b).bfloat16()


def _golden_mx_aligned(activation, scale_a, weights, scale_b):
    result = torch.zeros(activation.shape[0], weights.shape[1], dtype=torch.float32)
    for group in range(weights.shape[0] // MX_GROUP):
        start = group * MX_GROUP
        left = activation[:, start : start + MX_GROUP]
        right = weights[start : start + MX_GROUP]
        product = _golden_a5_mx_group_dot(left, right)
        scaled = product * scale_a[:, group : group + 1]
        scaled = scaled * scale_b[group : group + 1]
        result = result + scaled
    return result


def golden_gemm_mxfp8_to_fp32_dequantized(a, a_scale, b, b_scale, *, align_products=False):
    """Evaluate a dequantized MX matmul with the requested accumulation policy."""
    if not align_products:
        return shared.golden_gemm_mxfp8_to_fp32_dequantized(a, a_scale, b, b_scale)
    a_codes = a_scale.contiguous().view(torch.uint8)
    b_codes = b_scale.contiguous().view(torch.uint8)
    return _golden_mx_aligned(a.float(), decode_e8m0(a_codes), b.float(), decode_e8m0(b_codes))
