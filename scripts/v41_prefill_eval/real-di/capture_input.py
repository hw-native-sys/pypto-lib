# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from deepinfer.utils import allow_cuda_sync
from dump_kv import dump_kv


def install(model, directory, rank, prompt=None, fixed_ids=None):
    directory = Path(directory)
    from dump_engram import dump_engram

    dump_engram(model, directory, rank)
    if rank == 0 and os.getenv("DI_EXPORT_DENSE_BANK") == "1":
        from dump_weights import dump_weights

        dump_weights(model, directory, rank)
        for i, layer in enumerate(model.model.engram_runtime._layers):
            w = layer.fused_kv_projection.weight
            for name, tensor in (
                (f"engram_proj{i}-0.pt", w),
                (f"engram_proj{i}_sf-0.pt", w.sf),
                (f"engram_weight{i}-0.pt", layer.weight_fused),
            ):
                torch.save(tensor.detach().cpu().contiguous(), directory / name)

    @allow_cuda_sync()
    def snapshot(module, args, kwargs):
        cache = args[0] if args else kwargs["kv_caches"]
        metadata = args[1] if len(args) > 1 else kwargs["input_metadata"]
        tokens_per_rank = int(os.environ["DI_PREFILL_CHUNK"])
        tokens_per_request = int(os.getenv("DI_NONCACHED", "4096"))
        prefix = 131072 - tokens_per_request
        if not metadata.is_prompt or metadata.input_ids.numel() != tokens_per_rank:
            return
        if int(metadata.positions.flatten()[0]) != prefix:
            return
        handle.remove()
        random_gate = getattr(metadata, "gate_force_random", None)
        if random_gate is not None and bool(random_gate.any()):
            raise RuntimeError("Random gate weights invalidate the paired capture")
        tokens = metadata.input_ids.detach().contiguous().cpu()
        positions = metadata.positions.detach().contiguous().cpu()
        weight = model.model.embed_tokens.weight
        embedded = weight[metadata.input_ids.reshape(-1).long()].detach().contiguous().cpu()
        inputs = {"input_ids": tokens, "positions": positions, "x": embedded}
        if prompt:
            from prompt_bank import check_suffix

            inputs["prompt"] = prompt
            check_suffix(inputs, fixed_ids, tokens_per_rank, prompt)
        torch.save(inputs, directory / f"input-{rank}.pt")
        if tokens_per_rank == 4096:
            dump_kv(cache, metadata, directory, rank)
        else:
            from capture_multi_kv import capture

            capture(cache, metadata, directory, rank, tokens_per_request)
        print(f"[INPUT] Checkpoint X and KV captured on rank {rank}", flush=True)

    handle = model.model.register_forward_pre_hook(snapshot, with_kwargs=True)
    original_sample = model.sample

    @allow_cuda_sync()
    def sample(*args, **kwargs):
        if not (directory / f"input-{rank}.pt").exists():
            return original_sample(*args, **kwargs)
        sampler = kwargs.get("sampler_inputs", args[1] if len(args) > 1 else None)
        kernel = sampler.driver.kernel
        fields = {
            "seeds": kernel.seq_seeds,
            "positions": kernel.sample_positions,
            "top_ks": kernel.logits.top_ks,
            "top_ps": kernel.logits.top_ps,
            "temperatures": kernel.logits.temperatures,
        }
        torch.save(
            {k: t.detach().cpu().contiguous().clone() for k, t in fields.items()},
            directory / f"sampler-{rank}.pt",
        )
        model.sample = original_sample
        if int(os.environ["DI_PREFILL_CHUNK"]) != 4096:
            return original_sample(*args, **kwargs)

        # The first warmup is outside the timed window. Copy the raw LM head
        # before token masks, temperature or stochastic sampling can change it.
        from deepinfer.model_executor.layers import target_sampling

        get_logits = target_sampling.get_logits
        saved = []

        def observe(*values, **options):
            logits = get_logits(*values, **options)
            saved.append(logits.detach().float().cpu().clone())
            return logits

        with patch.object(target_sampling, "get_logits", observe):
            result = original_sample(*args, **kwargs)
        (row,) = saved
        if tuple(row.shape) != (1, 129280) or not bool(torch.isfinite(row).all()):
            raise ValueError("Invalid DeepInfer terminal logits")
        identity = prompt or {
            "input_sha256": hashlib.sha256((directory.parent / "fixed-input.json").read_bytes()).hexdigest()
        }
        record = {"rank": rank, "greedy": int(row[0].argmax()), **identity}
        (directory / f"greedy-{rank}.json").write_text(json.dumps(record))
        return result

    model.sample = sample
