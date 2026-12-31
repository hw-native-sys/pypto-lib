# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for the first Reuse layer across the 16K dispatch boundary."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import torch

from models.deepseek_v4_1_flash_lowlat.config import BLOCK_SIZE, T_PAD, WINDOW_CACHE_BYTES
from models.deepseek_v4_1_flash_lowlat.qkv_proj_rope import golden_window_publish


@pytest.mark.parametrize("second_width", [1, 8])
def test_reuse_window_at_16385(second_width):
    """Column 126 must see the same predecessor when it crosses a dispatch."""
    first = 16384
    generator = torch.Generator().manual_seed(305)
    rows = torch.randn(9, 512, generator=generator).bfloat16()
    angles = torch.randn(9, 32, generator=generator)
    history = torch.randint(256, (1, 3 * BLOCK_SIZE, 1, WINDOW_CACHE_BYTES), dtype=torch.uint8, generator=generator)
    history[:, 256:] = 0

    def attend(widths):
        cache = history.clone()
        start = 0
        for width in widths:
            end = start + width
            positions = torch.arange(first + start, first + end)
            slots = torch.full((T_PAD,), -1, dtype=torch.int64)
            slots[:width] = positions % (3 * BLOCK_SIZE)
            source = torch.zeros(T_PAD, 512, dtype=rows.dtype)
            source[:width] = rows[start:end]
            theta = torch.zeros(T_PAD, 32)
            theta[:width] = angles[start:end]
            golden_window_publish(
                dict(source=source, gamma=torch.ones_like(rows[0]), cos=theta.cos(), sin=theta.sin(),
                     slots=slots, cache=cache)
            )
            start = end
        # The last dispatch has position 16385 in row 1 or row 0.
        row = first + 1 - int(positions[0])
        assert row == (1 if len(widths) == 1 else 0)
        ids = slots[row] - torch.arange(BLOCK_SIZE - 1, -1, -1)
        assert ids.tolist() == list(range(130, 258))
        return cache[0, ids, 0]

    wide = attend([8])
    split = attend([1, second_width])
    assert torch.equal(wide[:126], history[0, 130:256, 0])
    assert wide[126].any() and wide[127].any() and not torch.equal(wide[126], wide[127])
    assert torch.equal(split, wide)


def test_reuse_query_refill_order():
    """In the linked Reuse kernel both sparse query loads must follow the release."""
    runtime = os.environ.get("DSV41_REUSE_V2_RUNTIME_DIR")
    if not runtime:
        pytest.skip("Set DSV41_REUSE_V2_RUNTIME_DIR to the compiled packed MLA graph")
    rank = Path(runtime) / "next_levels" / "decode_fwd_rank"
    kernels = json.loads((rank / "binary_manifest.json").read_text())["kernels"]
    image = next(k["binary"]["path"] for k in kernels if k["name"] == "mega_reuse_layer_tp8_aic")
    dump = subprocess.check_output(["llvm-objdump", "-d", rank / image], text=True)
    start = re.search(r"WAIT_INTRA_BLOCKI\.F\s+#10\b", dump)
    assert start
    region = dump[start.end():].split("LOAD_L1_TO_L0B_2DV2.b16", 1)[0]
    events = re.findall(r"WAIT_FLAGI\.MTE1\.MTE2\s+#3\b|MOV_OUT_TO_L1_MULTI_ND2NZ\.b16", region)
    assert [event.split()[0] for event in events] == [
        "WAIT_FLAGI.MTE1.MTE2",
        "MOV_OUT_TO_L1_MULTI_ND2NZ.b16",
        "MOV_OUT_TO_L1_MULTI_ND2NZ.b16",
    ]
