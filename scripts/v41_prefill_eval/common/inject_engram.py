# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Load DeepInfer's two real prefill Engram projections into PyPTO's prepacked banks."""

from pathlib import Path

import torch


def inject_engram(tensors, directory, rank, source_rank):
    """Copy raw weight bytes, paired MX exponents and the fused RMS gate, keeping all rank axes."""
    directory = Path(directory)
    N, K, G = 25600, 6144, 192
    weight = tensors["engram_wkv"][rank]
    scale = tensors["engram_wkv_scale"][rank]
    gate = tensors["engram_weight"][rank]
    padded_n = weight.shape[-1]
    assert padded_n >= N and padded_n % 16 == 0
    assert weight.is_contiguous() and weight.shape == (2, K, padded_n) and weight.element_size() == 1
    assert scale.is_contiguous() and scale.shape == (2 * G, padded_n) and scale.element_size() == 1
    assert gate.shape == (2, 4, 5120) and gate.dtype == torch.float32
    rows = weight.view(torch.uint8).view(2, padded_n, K)
    mx = scale.view(torch.uint8).view(2, padded_n // 16, G // 2, 16, 2)

    def read(name):
        return torch.load(
            directory / f"{name}-{source_rank}.pt", weights_only=True, map_location="cpu", mmap=True
        )

    for slot in (0, 1):
        w = read(f"engram_proj{slot}")
        sf = read(f"engram_proj{slot}_sf")
        g = read(f"engram_weight{slot}")
        assert w.shape == (N, K) and w.dtype == torch.float8_e4m3fn
        assert sf.shape == (N, G // 2) and sf.dtype == torch.int16
        assert g.shape == gate[slot].shape and g.dtype == gate.dtype
        # Engram's project kernel reads contiguous N-by-K rows in this nominal K-by-N argument.
        rows[slot, :N].copy_(w.view(torch.uint8))
        rows[slot, N:].zero_()
        # DeepInfer sf has stride (1, N). Read each uint16 pair in logical N, K/64 order.
        pairs = sf.contiguous().view(torch.uint8).view(N // 16, 16, G // 2, 2)
        mx[slot, : N // 16].copy_(pairs.permute(0, 2, 1, 3))
        mx[slot, N // 16 :].fill_(127)
        gate[slot].copy_(g)
