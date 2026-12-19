# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reverse the PyPTO file layout for DeepInfer without changing checkpoint bytes."""

import re
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=6)
def mapped(directory, projection, scales):
    directory = Path(directory)
    if scales:
        nbytes = 5120 * 2304 // 32
        suffix = "_scale"
    else:
        nbytes = 5120 * 2304 // 2
        suffix = ""
    file = directory / f"routed_{projection}{suffix}"
    assert file.stat().st_size == 8 * 40 * 52 * nbytes, file
    return torch.from_file(str(file), shared=True, size=8 * 40 * 52 * nbytes, dtype=torch.uint8).view(
        8, 40, 52, nbytes
    )


def decode_bytes(payload, scale, k, n, columns):
    count = payload.shape[0]
    panels = payload.reshape(count, n // columns, k // 256, columns // 128, 8, 128, 16)
    zn = panels.permute(0, 2, 4, 1, 3, 5, 6).contiguous().reshape(count, k // 32, n, 16)
    raw = zn.transpose(1, 2).contiguous().reshape(count, n, k // 2).view(torch.int8)
    blocks = []
    groups = k // 64
    panels = scale.reshape(count, n // columns, -1)
    for start in range(0, groups, 32):
        chunk = min(32, groups - start)
        rows = panels[:, :, start * columns * 2 : (start + chunk) * columns * 2]
        rows = rows.reshape(count, n // columns, columns // 16, chunk, 16, 2)
        blocks.append(rows.permute(0, 1, 3, 2, 4, 5))
    ordered = torch.cat(blocks, dim=2).permute(0, 2, 5, 1, 3, 4).contiguous()
    codes = ordered.reshape(count, k // 32, n).transpose(1, 2).contiguous()
    codes = torch.where(codes == 255, codes, codes - 6)
    return raw, codes


def layer_bank(directory, keys, rank, logical_ids):
    first = re.fullmatch(r"layers\.(\d+)\.ffn\.experts\.\d+\.(w[123])\.weight", keys[0])
    if not first:
        return None
    layer = int(first.group(1))
    expected = tuple(slot % 384 for slot in range(rank * 52, (rank + 1) * 52))
    assert tuple(logical_ids) == expected, (rank, logical_ids, expected)
    values = []
    factors = []
    for key in keys:
        match = re.fullmatch(r"layers\.(\d+)\.ffn\.experts\.\d+\.(w[123])\.weight", key)
        assert match and int(match.group(1)) == layer, key
        projection = match.group(2)
        k, n = (2304, 5120) if projection == "w2" else (5120, 2304)
        columns = 256 if projection == "w2" else 128
        w, s = decode_bytes(
            mapped(directory, projection, False)[rank, layer],
            mapped(directory, projection, True)[rank, layer],
            k,
            n,
            columns,
        )
        values.append(w)
        factors.append(s)
    if len(values) == 1:
        return values[0], factors[0]
    return torch.cat(values, dim=1), torch.cat(factors, dim=1)
