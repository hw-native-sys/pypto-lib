# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Copy the dense and draft portions of the checkpoint into a shared host buffer."""

import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

case = Path(__file__).resolve().parent
source = case / "checkpoint-engram-div4"
index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
needed = defaultdict(list)
for name, shard in index.items():
    if name.startswith("layers.") and (".ffn.experts." in name or ".engram.embed." in name):
        continue
    needed[shard].append(name)
dest = Path(tempfile.mkdtemp(prefix="prefill-dense-", dir=os.environ["PREFILL_STAGE_ROOT"]))
print(dest, flush=True)


def stage(shard):
    with (source / shard).open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
        selected = sorted(needed[shard], key=lambda key: header[key]["data_offsets"][0])
        entries = {}
        cursor = 0
        for name in selected:
            spec = header[name]
            begin, end = spec["data_offsets"]
            entries[name] = dict(spec, data_offsets=[cursor, cursor + end - begin])
            cursor += end - begin
        data = json.dumps(entries, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 8)
        with (dest / shard).open("xb") as output:
            output.write(len(data).to_bytes(8, "little"))
            output.write(data)
            for name in selected:
                begin, end = header[name]["data_offsets"]
                stream.seek(8 + size + begin)
                left = end - begin
                while left:
                    raw = stream.read(min(left, 32 << 20))
                    if not raw:
                        raise EOFError(name)
                    output.write(raw)
                    left -= len(raw)
            assert output.tell() == len(data) + 8 + cursor
        print(shard, len(entries), cursor, flush=True)
        return cursor


with ThreadPoolExecutor(max_workers=6) as pool:
    total = sum(pool.map(stage, needed))
print("bytes", total, flush=True)
ready = case / "real-dense-dir"
pending = ready.with_suffix(".part")
pending.write_text(str(dest) + "\n")
pending.replace(ready)
