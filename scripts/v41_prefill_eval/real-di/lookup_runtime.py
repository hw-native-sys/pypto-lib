# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Use checkpoint Engram values in the fixed-input capture, including the prefix."""

from pathlib import Path

import torch

DIRECTORY = Path(__file__).resolve().parent / "lookup"


def load(name):
    return torch.load(DIRECTORY / name, mmap=True, weights_only=True, map_location="cpu")


def install_weights(weights):
    plan = load("map.pt")

    @torch.no_grad()
    def load_tables(params, coverage, hf_dir):
        seen = set()
        rows = 0
        for name, key in coverage.engram_tables.items():
            if name not in params:
                continue
            param = params[name]
            layer = int(key.removeprefix("model.").split(".")[1])
            i = plan["layer_ids"].index(layer)
            width = plan["old_shards"][i]
            rank, remainder = divmod(param.row_start, width)
            if remainder or rank not in range(4) or param.shape != (width, 256) or layer in seen:
                raise ValueError("Unexpected Engram parameter shard")
            begin, end = plan["starts"][i][rank : rank + 2]
            count = end - begin
            bank = load(f"layer-{layer}.pt")
            # The destination is padded. Unreferenced rows may also be read
            # by scheduler placeholders, which do not represent prompt tokens.
            param.data.view(torch.uint8).zero_()
            param.sf.fill_(1.0)
            param.data[:count].view(torch.uint8).copy_(bank["weight"][begin:end])
            codes = bank["scale"][begin:end].to(torch.int32)
            param.sf[:count].copy_((codes << 23).view(torch.float32))
            seen.add(layer)
            rows += count
        if seen != set(plan["layer_ids"]):
            raise ValueError("Incomplete checkpoint Engram weights")
        print(f"[INPUT] Loaded {rows} real Engram rows on this rank", flush=True)
        return {"engram_tables": len(seen), "engram_rows": rows}

    weights._load_engram_tables = load_tables


def install_lookup(runtime):
    """Verify runtime full-table hashes before dispatching their equivalent local slots."""
    from deepinfer.utils import allow_cuda_sync
    from unittest.mock import patch

    plan = load("map.pt")
    original = runtime.fetch
    fetch = runtime._buffer.fetch
    device = runtime._multipliers.device
    sizes = plan["vocab_sizes"].to(device)
    offsets = plan["offsets"].to(device)
    rows = [layer.ngram_embedding.num_local_embeddings for layer in runtime._layers]
    with allow_cuda_sync():
        matching = torch.equal(runtime._multipliers.cpu(), plan["multipliers"])
    if rows != plan["old_shards"] or not matching:
        raise ValueError("Incompatible DeepInfer Engram parameters")
    cursor = 0

    @allow_cuda_sync()
    def mapped(hashes, *args, **kwargs):
        nonlocal cursor
        count = hashes.shape[1]
        # The fixed request is forked only after completing the 126976-token prefix.
        # Its two warmups and the captured request all consume the same suffix.
        begin = min(cursor, 126976)
        end = begin + count
        if end > 131072 or not torch.equal(hashes.cpu(), plan["hashes"][:, begin:end]):
            raise ValueError(f"Engram hash mismatch at token {begin} ({count} rows)")
        cursor = end
        slots = plan["slots"][:, begin:end].contiguous().to(device)
        return fetch(slots, *args, **kwargs)

    def prompt_lookup(ngram_token_ids, image_mask=None, is_prompt=False):
        if not is_prompt:
            return original(ngram_token_ids, image_mask, is_prompt)
        with (
            patch.object(runtime, "_vocab_sizes", sizes),
            patch.object(runtime, "_head_offsets", offsets),
            patch.object(runtime._buffer, "fetch", mapped),
        ):
            return original(ngram_token_ids, image_mask, is_prompt)

    runtime.fetch = prompt_lookup
