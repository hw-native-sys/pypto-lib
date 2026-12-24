# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Load Hugging Face Qwen3.5 text weights and pack the W8A8 decoder tensors."""

from pathlib import Path

import torch
from safetensors import safe_open

from models.qwen3_8_27b_w8a8.config import LINEAR_ATTENTION, Qwen38Config
from models.qwen3_8_27b_w8a8.contract import text_weight_specs
from models.qwen3_8_27b_w8a8.decode_projection import fuse_qkv_weight
from models.qwen3_8_27b_w8a8.weights import (
    TEXT_TENSORS, load_checkpoint_index, modelslim_quantize_rows, stacked_ab_weight,
)


TEXT_PREFIX = "model.language_model."


def load_checkpoint(path: Path, config: Qwen38Config) -> dict[str, torch.Tensor]:
    """Load the checkpoint tensors used by the text decoder."""
    path = Path(path)
    specs = [spec for spec in text_weight_specs(config) if not spec.is_zero_offset and spec.role != "weight_scale"]
    if config.tie_word_embeddings:
        specs = [spec for spec in specs if spec.name != TEXT_TENSORS["lm_w"]]
    shards = {}
    if path.is_dir():
        index = load_checkpoint_index(path, "model.safetensors.index.json")
        for spec in specs:
            if spec.name not in index:
                raise ValueError(f"Checkpoint index is missing {spec.name}")
            shards.setdefault(path / index[spec.name], []).append(spec)
    else:
        shards[path] = specs

    tensors = {}
    for filename, entries in shards.items():
        with safe_open(str(filename), framework="pt", device="cpu") as shard:
            for spec in entries:
                tensor = shard.get_tensor(spec.name)
                gdn_vector = spec.name.endswith((".linear_attn.A_log", ".linear_attn.norm.weight"))
                dtypes = (torch.bfloat16, torch.float32) if gdn_vector else (torch.bfloat16,)
                if tuple(tensor.shape) != spec.shape or tensor.dtype not in dtypes:
                    raise ValueError(f"{spec.name}: expected {spec.shape} and dtype in {dtypes}, "
                                     f"got {tuple(tensor.shape)} {tensor.dtype}")
                tensors[spec.name] = tensor
    if config.tie_word_embeddings:
        tensors[TEXT_TENSORS["lm_w"]] = tensors[TEXT_TENSORS["embed_weight"]]
    return tensors


def pack_layers(tensors: dict[str, torch.Tensor], config: Qwen38Config) -> list[dict[str, torch.Tensor]]:
    """Pack checkpoint tensors into the shared decoder's layer layouts."""
    layers = []
    for layer, kind in enumerate(config.layer_types):
        prefix = f"{TEXT_PREFIX}layers.{layer}."
        weights = {
            "norm_in_w": tensors[prefix + "input_layernorm.weight"],
            "norm_post_w": tensors[prefix + "post_attention_layernorm.weight"],
        }

        def quantize(name: str, tensor: torch.Tensor):
            weight, scale, _ = modelslim_quantize_rows(tensor)
            weights[name] = weight
            weights[name + "_scale"] = scale.flatten()

        for proj in ("gate", "up", "down"):
            quantize(f"w_{proj}", tensors[f"{prefix}mlp.{proj}_proj.weight"])
        if kind == LINEAR_ATTENTION:
            gdn = {name.removeprefix(prefix + "linear_attn."): value for name, value in tensors.items()
                   if name.startswith(prefix + "linear_attn.")}
            quantize("w_qkv", gdn["in_proj_qkv.weight"])
            quantize("w_z", gdn["in_proj_z.weight"])
            weights.update(
                w_ab=stacked_ab_weight(gdn), conv_w=gdn["conv1d.weight"].squeeze(1).T.float(),
                a_log=gdn["A_log"].bfloat16(), dt_bias=gdn["dt_bias"],
                norm_w=gdn["norm.weight"].bfloat16(), w_out=gdn["out_proj.weight"],
            )
        else:
            attn = prefix + "self_attn."
            for proj in ("q", "k", "v", "o"):
                quantize("w_" + proj, tensors[f"{attn}{proj}_proj.weight"])
            weights.update(q_norm_w=tensors[attn + "q_norm.weight"], k_norm_w=tensors[attn + "k_norm.weight"])
        layers.append(weights)
    return layers


def stack_weights(layers, config: Qwen38Config):
    """Build the common weight stacks and the decode-only fused QKV stack."""
    parts = {}
    for layer in layers:
        if "w_q" in layer:
            names = ("w_q", "w_k", "w_v", "w_q_scale", "w_k_scale", "w_v_scale")
            fused, scales = fuse_qkv_weight(*(layer[name] for name in names), config=config)
            layer = dict(layer, decode_w_qkv=fused, decode_w_qkv_scale=scales)
        for name, value in layer.items():
            parts.setdefault(name, []).append(value)
    return {name: torch.cat(values) for name, values in parts.items()}
