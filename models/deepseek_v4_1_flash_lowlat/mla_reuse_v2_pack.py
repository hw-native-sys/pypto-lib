# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Offline PyPTO NZ to pure-asc-k7 5faba80 Reuse V2 weight conversion.

The four compressor gains prefix a rank-local, immutable weight allocation.
This leaves the ten original tensors intact for fresh and Source projections,
including the single shared layer in B1. No activation is stored here.
"""

from collections.abc import Mapping

import numpy as np
import torch

_QA = 64 * 5280
_QB = 128 * 1320
_OB = 160 * 1056
_FULL = _OB + 32 * 4224
BANK_BYTES = 28 * _QA + 32 * _QB + 32 * _FULL
GAIN_ROWS = 4
_SHAPES = {"wq_a": (5120, 1280), "wkv": (5120, 512), "wq_b": (1280, 4096),
           "wo_a": (4096, 1024), "wo_b": (1024, 5120)}
# Seven body panels per octet, then both D64 rotary tails.
_BANDS = np.array([16 * q + i for q in range(4) for i in (*range(7), *range(8, 15), 7, 15)])
_TILES = np.array([2 * (4 * (b // 8) + b % 4) + (b >> 2 & 1) for b in range(32)])


def carrier_rows(banks: int) -> int:
    """Return the physical allocation in 512-BF16 rows for the fused graph."""
    if banks not in (1, 40):
        raise ValueError("Reuse V2 requires one shared bank or 40 target layers")
    return GAIN_ROWS + (1 if banks == 1 else 38) * (BANK_BYTES // 1024)


def _views(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if image.dtype != np.uint8 or image.size != BANK_BYTES or not image.flags.c_contiguous:
        raise ValueError("Expected one contiguous 24600576-byte Reuse V2 image")
    qa, qb, output = np.split(image.reshape(-1), (28 * _QA, 28 * _QA + 32 * _QB))
    return qa.reshape(28, _QA), qb.reshape(32, _QB), output.reshape(32, _FULL)


def _native(src: np.ndarray, panels: int, width: int) -> np.ndarray:
    # [panel, N32, K32, k, n] -> [panel, K32, N32, n, k].
    return src.reshape(panels, width // 32, -1, 32, 32).transpose(0, 2, 1, 4, 3)


def pack_bank(weights: Mapping[str, np.ndarray], out: np.ndarray | None = None) -> np.ndarray:
    """Pack one layer of raw NZ and MX_B_NN bytes into the native C++ Bank."""
    if out is None:
        out = np.empty(BANK_BYTES, np.uint8)
    qa, qb, output = _views(out)
    for name, (k, n) in _SHAPES.items():
        w, scale = weights[name], weights[name + "_scale"]
        if w.dtype != np.uint8 or scale.dtype != np.uint8 or w.size != k * n or scale.size != k * n // 32:
            raise ValueError(f"Invalid NZ or scale buffer for {name}")
        if name in ("wq_a", "wkv"):
            group = qa[:20] if name == "wq_a" else qa[20:]
            group[:, :327680].reshape(-1, 160, 2, 32, 32)[:] = _native(w, n // 64, 64)
            group[:, 327680:] = scale.reshape(-1, 10240)
        elif name == "wq_b":
            halves = _native(w, 64, 64)[_BANDS].reshape(32, 2, 40, 2048).transpose(0, 2, 1, 3)
            qb[:, :98304] = halves[:, :24].reshape(32, -1)
            qb[:, 98304:103424] = scale.reshape(64, 2560)[_BANDS].reshape(32, -1)
            qb[:, 103424:] = halves[:, 24:].reshape(32, -1)
        else:
            offset, width = (0, 160) if name == "wo_b" else (_OB, 32)
            end = offset + width * k
            output[:, offset:end] = _native(w, 32, width)[_TILES].reshape(32, -1)
            output[:, end:end + width * k // 32] = scale.reshape(32, -1)[_TILES]
    return out


def unpack_bank(image: np.ndarray) -> dict[str, np.ndarray]:
    """Return flat PyPTO bytes for inspecting or round-tripping a packed image."""
    qa, qb, output = _views(image)
    result = {}
    for name, (k, n) in _SHAPES.items():
        if name in ("wq_a", "wkv"):
            group = qa[:20] if name == "wq_a" else qa[20:]
            native, codes = group[:, :327680], group[:, 327680:]
        elif name == "wq_b":
            order = np.argsort(_BANDS)
            payload = np.concatenate((qb[:, :98304], qb[:, 103424:]), axis=1)
            native = payload.reshape(32, 40, 2, 2048).transpose(0, 2, 1, 3).reshape(64, -1)[order]
            codes = qb[:, 98304:103424].reshape(64, 2560)[order]
        else:
            offset, width = (0, 160) if name == "wo_b" else (_OB, 32)
            end = offset + width * k
            order = np.argsort(_TILES)
            native = output[order, offset:end]
            codes = output[order, end:end + width * k // 32]
        t = native.reshape(len(native), k // 32, -1, 32, 32)
        result[name] = t.transpose(0, 2, 1, 4, 3).flatten()
        result[name + "_scale"] = codes.flatten()
    return result


def pack_for_upload(tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Build the immutable resident input once, before device workers start."""
    ranks, banks = tensors["wq_a"].shape[:2]
    gains = tensors["compressor_norm_weight"]
    if gains.dtype != torch.bfloat16 or gains.shape != (ranks, GAIN_ROWS * 512):
        raise ValueError("Expected four canonical BF16 compressor gains per rank")
    dst = torch.empty((ranks, carrier_rows(banks) * 512), dtype=torch.bfloat16)
    dst[:, :GAIN_ROWS * 512].copy_(gains)
    layers = (0,) if banks == 1 else range(2, 40)
    views = {}
    for key in _SHAPES:
        for name in (key, key + "_scale"):
            views[name] = tensors[name].view(torch.uint8).reshape(ranks, banks, -1).numpy()
    for rank in range(ranks):
        images = dst[rank, GAIN_ROWS * 512:].view(torch.uint8).view(-1, BANK_BYTES).numpy()
        for i, layer in enumerate(layers):
            pack_bank({key: value[rank, layer] for key, value in views.items()}, images[i])
    return dst
