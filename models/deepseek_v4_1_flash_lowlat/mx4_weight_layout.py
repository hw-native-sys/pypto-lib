# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reversible routed weight storage permutations for native MXFP4 projections."""

import torch

from models.deepseek_v4_1_flash_lowlat import quant

D = 5120
W2_K = 2304
PANELS = 32
PANEL_N = 160
EXPERT_SHAPES = {
    "routed_w13": (36, 2, 2560, 64),
    "routed_w2": (PANELS, W2_K, PANEL_N // 2),
}


def _unpack_nibbles(data):
    return torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)


def to_native(field, broker):
    """Convert one or more experts. Preserve the broker's byte extent and E2M1 codes."""
    if broker.dtype != torch.uint8 or broker.shape[1:] != EXPERT_SHAPES[field]:
        raise ValueError(f"Unexpected {field} expert layout {broker.shape} {broker.dtype}")
    if field == "routed_w13":
        packed = quant._unpack_fp4_fractals(
            broker.reshape(-1, 2, D // 128, W2_K // 32, 8, 256), D, W2_K
        )
        codes = _unpack_nibbles(packed).reshape(-1, 2, D // 64, 64, W2_K)
    else:
        packed = quant.unpack_w2_zn_panels(broker)
        codes = _unpack_nibbles(packed).reshape(-1, PANELS, W2_K // 64, 64, PANEL_N)
    return quant.pack_fp4_e2m1(codes.transpose(-2, -1)).reshape_as(broker)


def to_broker(field, native):
    """Invert the native ZN permutation back to the pinned broker carrier."""
    if native.dtype != torch.uint8 or native.shape[1:] != EXPERT_SHAPES[field]:
        raise ValueError(f"Unexpected {field} native layout {native.shape} {native.dtype}")
    if field == "routed_w13":
        native = native.reshape(-1, 2, D // 64, W2_K, 32)
        codes = _unpack_nibbles(native).transpose(-2, -1).reshape(-1, 2, D, W2_K)
        return quant._pack_fp4_fractals(quant.pack_fp4_e2m1(codes), D, W2_K).reshape(
            (-1, *EXPERT_SHAPES[field])
        )
    native = native.reshape(-1, PANELS, W2_K // 64, PANEL_N, 32)
    codes = _unpack_nibbles(native).transpose(-2, -1).reshape(-1, PANELS, W2_K, PANEL_N)
    return quant.pack_w2_zn_panels(quant.pack_fp4_e2m1(codes)).reshape((-1, *EXPERT_SHAPES[field]))
