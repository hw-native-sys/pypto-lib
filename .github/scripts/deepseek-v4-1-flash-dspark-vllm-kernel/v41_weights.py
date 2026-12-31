# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Stream the local backbone, draft and heads from a V4.1 checkpoint."""

from contextlib import closing
from math import prod

import torch


def _stage_slots(info, counts, slices, device):
    """Copy each ABI slot once. Its leading dimension may be flattened in the graph."""
    from pypto.ir.param_info import _to_torch_dtype

    remaining = {(name, slot) for name, n in counts.items() for slot in range(n)}
    values = {}
    for name, slot, host in slices:
        if (name, slot) not in remaining:
            raise ValueError(f"Unexpected or repeated weight slot {name}[{slot}]")
        shape = tuple(info[name].shape)
        if host.dtype != _to_torch_dtype(info[name].dtype):
            raise ValueError(f"Wrong weight dtype for {name}[{slot}]")
        if host.device.type != "cpu" or prod(shape) != host.numel() * counts[name]:
            raise ValueError(f"Wrong weight extent for {name}[{slot}]")
        nz = info[name].layout == "NZ"
        if name not in values:
            if nz:
                values[name] = torch.ops.npu.empty_with_format(
                    list(shape), dtype=host.dtype, device=device, acl_format=29,
                )
            else:
                values[name] = torch.empty(shape, device=device, dtype=host.dtype)
        bank = values[name]
        if bank.dtype != host.dtype or bank.untyped_storage().nbytes() != host.nbytes * counts[name]:
            raise ValueError(f"Inconsistent storage for {name}")
        if nz:
            from dspark_weights import physical_byte_view

            target = physical_byte_view(bank, slot * host.nbytes, host.nbytes)
        else:
            target = bank.view(torch.uint8).reshape(counts[name], -1)[slot]
        target.copy_(host.contiguous().view(torch.uint8).reshape(-1))
        remaining.remove((name, slot))
    if remaining:
        raise ValueError(f"Unfilled weight slots {sorted(remaining)[:5]}")
    return values


def _backbone(kernel, checkpoint, topology, rank, device):
    import decode_fwd
    from pypto_serving.model.deepseek_v41.weight_loader import (
        _DECODE_WEIGHT_FIELDS, DecodeWeightLayout, iter_decode_weight_slices,
    )

    layout = DecodeWeightLayout.from_lib(decode_fwd, tp_size=1)
    fields = kernel.inputs & _DECODE_WEIGHT_FIELDS
    if (layout.world != topology.world or not layout.native_moe or "wqkv" not in fields
            or fields & {"routed_w1", "routed_w3"}):
        raise ValueError("Expected rank-local MegaMoE banks and separately bound native W13")
    counts = {name: layout.slots(name) for name in fields}
    # The loader keeps one leading rank dimension. Only W2 and the scales
    # are resident routed banks. The kernel already owns the W13 tables.
    with closing(iter_decode_weight_slices(
        checkpoint, topology, parallel_experts=True, native_moe=True, ep_rank=rank,
    )) as source:
        def local_slices():
            for item in source:
                if item.name in fields:
                    if len(item.value) != 1:
                        raise ValueError("Expected a single EP rank per checkpoint slice")
                    yield item.name, item.slot, item.value[0]

        return _stage_slots(kernel.info, counts, local_slices(), device)


def _vocab_weight(module, shape, device):
    """Borrow a complete, unpadded TP1 vocabulary in checkpoint order."""
    import torch_npu

    weight = getattr(module, "weight", None)
    shard = getattr(module, "shard_indices", None)
    if (
        not isinstance(weight, torch.Tensor) or getattr(module, "tp_size", None) != 1
        or getattr(module, "org_vocab_size", None) != shape[0]
        or getattr(module, "num_added_embeddings", None) != 0
        or getattr(shard, "org_vocab_start_index", None) != 0
        or getattr(shard, "org_vocab_end_index", None) != shape[0]
        or tuple(weight.shape) != shape or weight.dtype != torch.bfloat16
        or weight.device != device or not weight.is_contiguous() or weight.storage_offset() != 0
        or torch_npu.get_npu_format(weight) not in (0, 2)
    ):
        return None
    return weight.detach()


def _vocabulary(loader, device, language_model):
    from dspark_weights import physical_byte_view

    vocab, hidden = loader.config.vocab_size, loader.config.hidden_size
    shape = (vocab, hidden)
    if hidden % 16 or vocab % 16:
        raise ValueError(f"BF16 NZ output head needs multiples of 16, got {shape}")
    backbone = language_model.model
    if getattr(backbone, "engram_rotated", False):
        language_model = backbone = None
    embedding = _vocab_weight(getattr(backbone, "embed_tokens", None), shape, device)
    source = _vocab_weight(getattr(language_model, "lm_head", None), shape, device)
    from_checkpoint = embedding is None
    if from_checkpoint:
        embedding = torch.empty(shape, device=device, dtype=torch.bfloat16)
    head = torch.ops.npu.empty_with_format([hidden, vocab], dtype=torch.bfloat16, device=device, acl_format=29)
    if head.untyped_storage().nbytes() != vocab * hidden * head.element_size():
        raise ValueError("Unexpected padding in the DSpark NZ output head")
    for first in range(0, vocab, 2048):
        stop = min(first + 2048, vocab)
        if from_checkpoint:
            embedding[first:stop].copy_(loader.load_rows("embed.weight", first, stop).weight)
        rows = source[first:stop] if source is not None else loader.load_rows("head.weight", first, stop).weight
        # Transposed NZ is contiguous in [vocabulary block, hidden row, token] order.
        packed = rows.reshape(-1, 16, hidden).transpose(1, 2).contiguous().view(torch.uint8).reshape(-1)
        physical_byte_view(head, first * hidden * head.element_size(), packed.nbytes).copy_(packed)
    return {"target_embedding_weight": embedding, "draft_embedding_weight": embedding,
            "lm_head_weight": head, "markov_lm_head_weight": head}


def _draft_and_heads(kernel, loader, device, language_model):
    from pypto_serving.model.deepseek_v41.dspark_resources import _DRAFT_MODEL_KEYS, _MARKOV_MODEL_KEYS
    from pypto_serving.model.deepseek_v41.dspark_weights import V41DSparkWeightContract

    contract = V41DSparkWeightContract(loader)
    contract.validate_index()
    values = _vocabulary(loader, device, language_model)
    counts = {"draft_" + k: 3 for k in _DRAFT_MODEL_KEYS - {"window_cache", "embedding_weight"}}
    counts.update({name: 1 for name in ("draft_main_norm_weight", "draft_main_proj_weight", "draft_main_proj_scale")})
    counts.update({"markov_" + k: 1 for k in _MARKOV_MODEL_KEYS - {"lm_head_weight"}})
    counts["final_norm_weight"] = 1

    def slices():
        yield "final_norm_weight", 0, loader.load("norm.weight").weight
        for field, host in contract.load_heads().tensors.items():
            if field not in _DRAFT_MODEL_KEYS | _MARKOV_MODEL_KEYS:
                raise ValueError(f"Unknown DSpark checkpoint head {field}")
            key = ("draft_" if field in _DRAFT_MODEL_KEYS else "markov_") + field
            yield key, 0, host
        for layer in range(3):
            for field, host in contract.load_layer_packed(layer).tensors.items():
                key = "draft_" + field
                if key in counts:
                    if tuple(kernel.info[key].shape) != (3, *host.shape):
                        raise ValueError(f"Incompatible draft shape at layer {layer} for {key}")
                    yield key, layer, host

    values.update(_stage_slots(kernel.info, counts, slices(), device))
    return values


def stage_weights(kernel, checkpoint, model, group, rank, device):
    from dspark_kernel import rank_local_stage
    from pypto_serving.model.deepseek_v41.topology import SegmentTopology
    from pypto_serving.model.deepseek_v41.weight_loader import V41WeightLoader
    from v41_engram import bind_native_tables, stage_projections

    with rank_local_stage(group, "bind native Engram and W13 owners"):
        topology = SegmentTopology.for_decode(dp=8, lm_head_tp=1)
        loader = V41WeightLoader(checkpoint, ep_size=8, ep_rank=rank, max_load_bytes=2 << 30, native_moe=True)
        bindings = bind_native_tables(model, loader, kernel, device)
        weights = {name: item.view for name, item in bindings.items()}
    with rank_local_stage(group, "load rank-local backbone"):
        weights.update(_backbone(kernel, checkpoint, topology, rank, device))
    with rank_local_stage(group, "load draft weights and heads"):
        weights.update(_draft_and_heads(kernel, loader, device, model.language_model))
    weights.update(stage_projections(kernel, checkpoint, topology, group, device))
    return weights, bindings
