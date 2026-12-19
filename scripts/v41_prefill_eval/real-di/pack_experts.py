# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pack real checkpoint experts with DeepInfer's initial 416-slot permutation."""

import json
import os
import mmap
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch
from pack_reference import pack_native_expert as pack

root = Path(os.environ["PREFILL_CHECKPOINT"])
case = Path(__file__).resolve().parent
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

torch.set_num_threads(2)


@lru_cache(maxsize=8)
def shard(name):
    with (root / name).open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        specs = json.loads(stream.read(size))
        return mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY), size + 8, specs


def read(key, dtype):
    mapped, offset, specs = shard(index[key])
    spec = specs[key]
    start, stop = spec["data_offsets"]
    view = torch.frombuffer(mapped, dtype=torch.uint8, count=stop - start, offset=offset + start)
    return view.view(dtype).reshape(spec["shape"])


destination = Path(tempfile.mkdtemp(prefix="prefill-moe-", dir=os.environ["PREFILL_STAGE_ROOT"]))
(case / "real-moe-dir").write_text(str(destination) + "\n")
sizes = {}
outputs = {}
for projection in ("w1", "w2", "w3"):
    k, n = (2304, 5120) if projection == "w2" else (5120, 2304)
    for suffix, size in (("", k * n // 2), ("_scale", k * n // 32)):
        key = f"routed_{projection}{suffix}"
        sizes[key] = size * 52
        file = destination / key
        with file.open("xb") as stream:
            stream.truncate(8 * 40 * 52 * size)
        outputs[key] = torch.from_file(
            str(file), shared=True, size=8 * 40 * 52 * size, dtype=torch.uint8
        ).view(8, 40, 52, size)
(case / "real-moe-sizes.json").write_text(json.dumps(sizes, indent=2) + "\n")


def pack_layer(layer):
    # A concurrent host job may start after the initial room check.
    # Leave enough memory for a complete replay and the OS.
    deadline = time.monotonic() + 3600
    while int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) < 125 * 1024**2:
        if time.monotonic() > deadline:
            raise RuntimeError("Insufficient RAM for expert staging")
        time.sleep(10)
    for expert in range(384):
        slots = (expert, 384 + expert) if expert < 32 else (expert,)
        for projection in ("w1", "w2", "w3"):
            key = f"routed_{projection}"
            stem = f"layers.{layer}.ffn.experts.{expert}.{projection}"
            w = read(stem + ".weight", torch.int8)
            s = read(stem + ".scale", torch.float8_e8m0fnu)
            packed, scales = pack(w, s, is_w2=projection == "w2")
            for slot in slots:
                rank, local = divmod(slot, 52)
                outputs[key][rank, layer, local].copy_(packed.view(torch.uint8).flatten())
                outputs[key + "_scale"][rank, layer, local].copy_(scales.view(torch.uint8).flatten())
    print(f"Packed target layer {layer + 1}/40", flush=True)


# Layers own disjoint ranges of the mapped output banks.
with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(pack_layer, range(40)))
(case / "real-moe-ready").touch()
