# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import json
import mmap
import os
from functools import lru_cache
from pathlib import Path

import torch

root = Path(os.environ["PREFILL_CHECKPOINT"])
names = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


@lru_cache(maxsize=4)
def shard_for(name):
    staged = Path((Path(__file__).resolve().parent.parent / "real-di/real-dense-dir").read_text().strip())
    with (staged / name).open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        specs = json.loads(stream.read(size))
        return mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY), size + 8, specs


def read_checkpoint(key, dtype):
    mapped, base, specs = shard_for(names[key])
    spec = specs[key]
    start, stop = spec["data_offsets"]
    buf = torch.frombuffer(mapped, dtype=torch.uint8, count=stop - start, offset=base + start)
    return buf.view(dtype).reshape(spec["shape"])
