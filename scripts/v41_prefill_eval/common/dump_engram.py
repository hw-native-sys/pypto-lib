# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from pathlib import Path

import torch

tokens = int(Path(__file__).with_name("tokens").read_text())


def _reference(blob):
    ids = blob["ngram_token_ids"].long()
    prod = ids[None] * blob["multipliers"].long()[:, None]
    value = prod[:, :, 0].clone()
    heads = []
    for i in (1, 2, 3):
        value.bitwise_xor_(prod[:, :, i])
        heads.append(value[..., None].remainder(blob["vocab_sizes"].long()[:, None, i - 1]))
    return torch.cat(heads, -1).int() + blob["offsets"][:, None]


def engram_inputs(out_dir, table_rows=96014336, *, validate_hashes=True):
    """Return [8,2*tokens*24,1] int32 IDs with the same owners and per-shard address equivalence.

    table_rows is the CLI global --engram-table-rows before division into 4 ranks.
    For table_rows=96014336 preserve every local row number. For smaller tables
    remap unique touched rows at group scope to preserve equality across requests.
    """
    blobs = [
        torch.load(Path(out_dir) / f"engram-rank{rank}.pt", map_location="cpu", weights_only=True)
        for rank in range(8)
    ]
    old_shards = blobs[0]["shard_rows"]
    lookup = Path(out_dir).parent / "lookup"
    real = Path(__file__).with_name("accuracy-only").is_file()
    if real:
        plan = torch.load(lookup / "map.pt", map_location="cpu", weights_only=True, mmap=True)
        if tokens != 4096 or old_shards != plan["old_shards"]:
            raise ValueError("Wrong lookup layout for fixed-input accuracy")
    for r, blob in enumerate(blobs):
        assert blob["layer_ids"] == [1, 14] and blob["shard_rows"] == old_shards
        assert blob["hashes"].shape == (2, tokens, 24) and blob["hashes"].dtype == torch.int32
        if real and not (
            blob.get("real_table")
            and torch.equal(blob["hashes"], plan["hashes"][:, -tokens:])
            and torch.equal(blob["ngram_token_ids"], plan["ngram_token_ids"][-tokens:])
        ):
            raise ValueError(f"Unexpected full-vocabulary Engram hashes on rank {r}")
        if validate_hashes:
            assert torch.equal(blob["hashes"], _reference(blob)), f"hash mismatch rank {r}"
    if real:
        data = plan["slots"][:, -tokens:].expand(8, -1, -1, -1).clone().long()
    else:
        data = torch.stack([b["hashes"] for b in blobs]).long()
    assert (data >= 0).all()
    shard = (table_rows + 3) // 4
    for l, old in enumerate(old_shards):
        for first in (0, 4):
            ids = data[first : first + 4, l]
            owner = ids // old
            assert owner.max() < 4
            local = ids.remainder(old)
            if old > shard:
                for dst in range(4):
                    mask = owner == dst
                    rows, idx = local[mask].unique(sorted=True, return_inverse=True)
                    if rows.numel() > shard:
                        raise ValueError("Too few rows for compact Engram lookup")
                    local[mask] = idx
            ids.copy_(owner * shard + local)
            assert torch.equal(ids // shard, owner)
    return data.reshape(8, 2 * tokens * 24, 1).int().contiguous()
