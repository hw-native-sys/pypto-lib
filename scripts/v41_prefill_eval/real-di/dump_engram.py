# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Capture real prompt hash tensors once at DeepInfer's Engram boundary.

Call dump_engram(model, out_dir, rank) after add_benchmark_batch() and before
the full_step() of interest. No modules or tensor values are modified; the
temporary function wrapper restores the original before saving the payload.
"""

import os
from pathlib import Path

import torch
from deepinfer.utils import allow_cuda_sync


def dump_engram(model, out_dir, rank):
    """Install a one-shot observer and return an explicit uninstall callback."""
    from deepinfer.model_executor.models.v4_modules import engram as em

    rt = model.model.engram_runtime
    if rt is None:
        raise RuntimeError("Expected Engram in V4.1 target model")
    ns = em.tile_kernels.engram
    orig = ns.engram_hash
    path = Path(out_dir) / f"engram-rank{rank}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    shards = [int(lyr.ngram_embedding.num_local_embeddings) for lyr in rt._layers]
    layers = [int(lyr.layer_id) for lyr in rt._layers]

    def uninstall():
        if ns.engram_hash is capture:
            ns.engram_hash = orig

    @allow_cuda_sync()
    def capture(*args, **kwargs):
        hashes = orig(*args, **kwargs)
        if tuple(hashes.shape) != (2, int(os.environ["DI_PREFILL_CHUNK"]), 24):
            return hashes
        uninstall()
        ids = args[0] if args else kwargs["ngram_token_ids"]
        blob = dict(
            hashes=hashes.detach().cpu().contiguous(),
            ngram_token_ids=ids.detach().cpu().contiguous(),
            shard_rows=shards,
            layer_ids=layers,
            multipliers=rt._multipliers.detach().cpu(),
            vocab_sizes=rt._vocab_sizes.detach().cpu(),
            offsets=rt._head_offsets.detach().cpu(),
            real_table=os.environ.get("DI_ACCURACY_ONLY") == "1",
        )
        torch.save(blob, path)
        print(
            f"Captured prompt Engram rank={rank} shape={tuple(hashes.shape)} shards={shards} file={path}",
            flush=True,
        )
        return hashes

    ns.engram_hash = capture
    return uninstall
