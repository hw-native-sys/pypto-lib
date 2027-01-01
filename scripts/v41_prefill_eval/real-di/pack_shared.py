# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare the checkpoint's shared FFN after the routed expert bank."""

import json
import os
import tempfile
from pathlib import Path

import torch
from checkpoint_io import read_checkpoint
from quant import pack_fp8_nz, pack_mx_b_scale


def panel(key, layer):
    projection = key.removeprefix("shared_").removesuffix("_scale")
    prefix = f"layers.{layer}.ffn.shared_experts.{projection}"
    if key.endswith("_scale"):
        scales = read_checkpoint(prefix + ".scale", torch.float8_e8m0fnu)
        return pack_mx_b_scale(scales.view(torch.uint8).repeat_interleave(32, 0).T.contiguous()).flatten()

    k, n = (2304, 5120) if projection == "w2" else (5120, 2304)
    columns = 256 if projection == "w2" else 128
    weight = read_checkpoint(prefix + ".weight", torch.float8_e4m3fn)
    nz = pack_fp8_nz(weight.T).view(torch.uint8)
    panels = nz.reshape(n // columns, columns // 32, k // 256, 16, 16, 32)
    return panels.permute(0, 2, 1, 3, 4, 5).contiguous().flatten()


root = Path(__file__).resolve().parent
ready = root / "real-shared.json"
assert not ready.exists()
destination = Path(tempfile.mkdtemp(prefix="prefill-shared-", dir=os.environ["PREFILL_STAGE_ROOT"]))
torch.set_num_threads(4)
sizes = {}
for projection in ("w1", "w2", "w3"):
    for suffix in ("", "_scale"):
        key = f"shared_{projection}{suffix}"
        layers = torch.stack([panel(key, layer) for layer in range(40)])
        count = layers.numel() * 8
        target = torch.from_file(str(destination / key), shared=True, size=count, dtype=torch.uint8)
        target.view(8, *layers.shape).copy_(layers)
        assert all(torch.equal(row, layers) for row in target.view(8, *layers.shape))
        sizes[key] = count
        print(key, count, flush=True)
pending = ready.with_suffix(".tmp")
pending.write_text(json.dumps({"path": str(destination), "sizes": sizes}, indent=2))
pending.replace(ready)
