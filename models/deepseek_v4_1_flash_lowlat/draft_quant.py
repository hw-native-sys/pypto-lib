# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Offline conversion of legacy TP8 Draft NZ banks for the grouped draft kernel."""

import torch

from .quant import unpack_routed_nz


def _pair_k(weight: torch.Tensor) -> torch.Tensor:
    """Transpose a packed [64, N/2] matrix to [N, 32], with even K low."""
    even, odd = weight[..., ::2, :], weight[..., 1::2, :]
    lo = (even & 15) | (odd << 4)
    hi = (even >> 4) | (odd & 240)
    return torch.stack((lo, hi), dim=-1).flatten(-2).transpose(-2, -1).contiguous()


def pack_draft_routed_nz(
    w13: torch.Tensor, s13: torch.Tensor, w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert legacy lane-interleaved NZ to grouped expert strips, keeping the ABI.

    W13 has three N96 strips followed by the original N32 padding. Each
    strip alternates gate and up for each K64. S13 follows the same strips,
    with one MX_B_NN plane per projection. W2 has 32 N160 owners each
    holding five K64 panels. The original S2 and shared banks pass through.
    """
    if w13.dtype != torch.uint8 or w2.dtype != torch.uint8 or s13.element_size() != 1:
        raise TypeError("Expected packed E2M1 weights and byte scales")
    if w13.shape[-4:] != (5, 2, 2560, 64) or w2.shape[-3:] != (32, 320, 80) or s13.shape[-1] != 102400:
        raise ValueError("Expected TP8 Draft NZ expert panels")
    a, b = w13.reshape(-1, 5, 2, 2560, 64), w2.reshape(-1, 32, 320, 80)
    scales = s13.view(torch.uint8).reshape(-1, 102400)
    if len(a) != len(b) or len(a) != len(scales):
        raise ValueError("Draft W13, S13 and W2 must have the same expert count")

    out13, out2, out_s = torch.empty_like(a), torch.empty_like(b), torch.empty_like(scales)
    for first in range(0, len(a), 8):
        group = slice(first, first + 8)
        n = len(a[group])
        up, down = unpack_routed_nz(a[group], b[group])
        lanes = up.view(n, 5, 2, 20, 2, 64, 2, 32).permute(0, 3, 2, 4, 6, 5, 1, 7)
        values = _pair_k(lanes.reshape(n, 80, 2, 64, 160))
        codes = scales[group].view(n, 5, 2, 4, 2560).transpose(1, 2).reshape(n, 2, 20, 2560)
        for start, end in ((0, 96), (96, 192), (192, 288), (288, 320)):
            out13[group].view(n, -1)[:, start * 5120 : end * 5120] = values[:, :, :, start:end].flatten(1)
            out_s[group, start * 320 : end * 320] = codes[:, :, start // 16 : end // 16].flatten(1)
        owners = down.transpose(1, 2).reshape(n, 320, 32, 80).transpose(1, 2)
        out2[group] = _pair_k(owners.reshape(n, 32, 5, 64, 80)).reshape_as(b[group])
    return out13.view_as(w13), out_s.view_as(s13).view(s13.dtype), out2.view_as(w2)


def repack_draft_verifier_(specs: list) -> None:
    """Repack a populated verify_real1017 fixture in bounded eight-expert batches."""
    values = {spec.name: spec.init_value for spec in specs}
    w13 = values["draft_routed_w13"].view(-1, 5, 2, 2560, 64)
    s13 = values["draft_routed_w13_scale"].view(-1, 102400)
    w2 = values["draft_routed_w2"].view(-1, 32, 320, 80)
    if len(w13) != len(w2) or len(w13) != len(s13) or len(w13) % 128:
        raise ValueError("Expected complete Draft banks with 128 experts each")
    for first in range(0, len(w13), 8):
        group = slice(first, first + 8)
        dst = w13[group], s13[group], w2[group]
        for target, packed in zip(dst, pack_draft_routed_nz(*dst), strict=True):
            target.copy_(packed)
