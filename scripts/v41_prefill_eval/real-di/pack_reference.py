# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import torch


def pack_megamoe_routed_panels(
    weight: torch.Tensor,
    *,
    k: int,
    n: int,
    is_w2: bool,
) -> torch.Tensor:
    """Reorder ZN FP4 routed expert weights into contiguous 128-column sub-panels."""
    panel_cols = 256 if is_w2 else 128
    sub_panels = panel_cols // 128
    if k % 256 or n % panel_cols:
        raise ValueError(f"routed MegaMoE panel shape ({k}, {n}) must align to (256, {panel_cols})")
    zn = (
        weight.contiguous()
        .view(torch.uint8)
        .reshape(
            -1,
            k // 256,
            8,
            n // panel_cols,
            sub_panels,
            128,
            16,
        )
    )
    return zn.permute(0, 3, 1, 4, 2, 5, 6).contiguous().reshape(weight.shape)


def pack_megamoe_routed_scales(
    scaled_kn: torch.Tensor,
    *,
    k: int,
    n: int,
    is_w2: bool,
) -> torch.Tensor:
    """Pack E8M0 routed expert scales ([..., K/32, N]) into 32-pair L1 chunks."""
    panel_cols = 256 if is_w2 else 128
    if k % 64 or n % panel_cols:
        raise ValueError(f"routed MegaMoE scale shape ({k}, {n}) must align to (64, {panel_cols})")
    blocks = (
        scaled_kn.contiguous()
        .view(torch.uint8)
        .reshape(-1, k // 64, 2, n // panel_cols, panel_cols // 16, 16)
        .permute(0, 3, 1, 4, 5, 2)
    )
    chunks = [
        chunk.permute(0, 1, 3, 2, 4, 5).reshape(blocks.shape[0], n // panel_cols, -1)
        for chunk in torch.split(blocks, 32, dim=2)
    ]
    return torch.cat(chunks, dim=-1).contiguous().reshape(scaled_kn.shape).view(scaled_kn.dtype)


def pack_native_expert(weight, scale, *, is_w2: bool = False):
    """Pack checkpoint FP4 as sub-paneled ZN bytes and E8M0 scales into 32-pair L1 chunks."""
    n, half_k = weight.shape
    k = 2 * half_k
    packed = weight.contiguous().view(torch.uint8).unflatten(-1, (-1, 16))
    packed = packed.transpose(-3, -2).contiguous()
    packed = pack_megamoe_routed_panels(
        packed,
        k=k,
        n=n,
        is_w2=is_w2,
    ).reshape(n * half_k // 128, 128)

    # MegaMoE expands FP4 values divided by 64. Restore the exponent in the scale.
    codes = scale.contiguous().view(torch.uint8)
    if not bool(((codes <= 248) | (codes == 255)).all()):
        raise ValueError("MegaMoE routed weight scale exponent must be 0..248 or 255")
    scaled_kn = torch.where(codes == 255, codes, codes + 6).T.contiguous().view(scale.dtype)
    packed_scale = pack_megamoe_routed_scales(scaled_kn, k=k, n=n, is_w2=is_w2)
    return packed, packed_scale.reshape(k // 32, n)
