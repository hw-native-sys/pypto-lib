# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resident single-card inference from the symmetric W8A8 text checkpoint."""
import json
from pathlib import Path

import torch

from models.qwen3_5_0_8b.model import Model as ResidentModel
from models.qwen3_8_27b.config import QWEN3_8_27B as CONFIG
from models.qwen3_8_27b_2.forward import clear_owner, fork_owner, forward, prefill
from models.qwen3_8_27b.weights import load_text_weights


def panel_weight(weight):
    n, k = weight.shape
    channels = 128 if n % 128 == 0 else 32
    fragment = 32 // weight.element_size()
    return weight.reshape(n // channels, channels, k // fragment, fragment).transpose(1, 2).reshape(n, k)


def load_weights(path):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())["text_config"]
    expected = {key: value for key, value in vars(CONFIG).items() if key not in ("name", "rope_theta")}
    expected.update(layer_types=list(CONFIG.layer_types), tie_word_embeddings=False,
                    hidden_act="silu", attn_output_gate=True)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unsupported 27B checkpoint {key}={config.get(key)!r}")
    rope = config["rope_parameters"]
    if (rope["rope_type"], rope["rope_theta"], rope["partial_rotary_factor"]) != ("default", CONFIG.rope_theta, 0.25):
        raise ValueError("Unsupported text rotary frequencies")
    weights = load_text_weights(path)
    prefix = "model.language_model."
    yield weights.pop(prefix + "embed_tokens.weight")
    yield panel_weight(weights.pop("lm_head.weight"))

    all_layers = range(CONFIG.num_hidden_layers)
    linear = CONFIG.layers_of_type("linear_attention")
    full = CONFIG.layers_of_type("full_attention")

    def stack(layers, names, transform=None):
        output = None
        for row, layer in enumerate(layers):
            parts = [weights.pop(f"{prefix}layers.{layer}.{name}") for name in names]
            value = torch.cat(parts) if len(parts) > 1 else parts[0]
            if transform:
                value = transform(value)
            if output is None:
                output = torch.empty((len(layers), *value.shape), dtype=value.dtype)
            output[row].copy_(value)
        return output

    def quantized(layers, names):
        yield stack(layers, [n + ".weight" for n in names], panel_weight)
        scale = stack(layers, [n + ".weight_scale" for n in names])
        if not (torch.isfinite(scale) & (scale > 0)).all():
            raise ValueError(f"Invalid channel scales for {names}")
        yield scale

    def norm(w):
        return 1.0 + w.float()

    yield stack(all_layers, ["input_layernorm.weight"], norm)
    yield stack(all_layers, ["post_attention_layernorm.weight"], norm)
    yield from quantized(all_layers, ["mlp.gate_proj", "mlp.up_proj"])
    yield from quantized(all_layers, ["mlp.down_proj"])
    yield from quantized(linear, ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"])
    yield stack(linear, ["linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"], panel_weight)
    yield stack(linear, ["linear_attn.conv1d.weight"], lambda w: w[:, 0].T)
    yield stack(linear, ["linear_attn.A_log"], lambda w: -w.float().exp())
    yield stack(linear, ["linear_attn.dt_bias"], torch.Tensor.float)
    yield stack(linear, ["linear_attn.norm.weight"])
    yield stack(linear, ["linear_attn.out_proj.weight"], panel_weight)
    yield from quantized(full, ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"])
    yield stack(full, ["self_attn.q_norm.weight"], norm)
    yield stack(full, ["self_attn.k_norm.weight"], norm)
    yield from quantized(full, ["self_attn.o_proj"])
    yield norm(weights.pop(prefix + "norm.weight"))[None]
    if weights:
        raise ValueError(f"Unconsumed checkpoint tensors: {list(weights)[:3]}")


class Model(ResidentModel):
    # Bound the host-built graph when each row can select a different recurrent state.
    packed_prefill_limit = 16
    wide_prefill_kernel = staticmethod(prefill)
    forward_kernel = staticmethod(forward)
    clear_kernel = staticmethod(clear_owner)
    fork_kernel = staticmethod(fork_owner)
    load_weights = staticmethod(load_weights)
    linear_layers, attention_layers = CONFIG.num_linear_layers, CONFIG.num_full_attention_layers
    conv_width, state_width, kv_heads = CONFIG.qkv_width, CONFIG.value_width, CONFIG.num_key_value_heads

    def prefill_packed(self, chunks, *, greedy=False):
        if len(chunks) <= 1 or all(len(tokens) < 64 for tokens, *_ in chunks):
            return super().prefill_packed(chunks, greedy=greedy)
        if len(chunks) > 16 or len({chunk[2] for chunk in chunks}) != len(chunks):
            raise ValueError("A packed prefill requires at most 16 distinct owners")
        for tokens, start, owner, _ in chunks:
            ids = torch.as_tensor(tokens)
            if (ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64) or len(ids) == 0
                    or not 0 <= start <= self.capacity - len(ids) or not 0 <= owner < self.slots
                    or torch.any((ids < 0) | (ids >= CONFIG.vocab_size))):
                raise ValueError("Invalid packed prefill chunk")
        tails = []
        for tokens, start, owner, emit in chunks:
            # A long same-owner span uses wide cube tiles. Batch its final logit with the other requests.
            body = len(tokens) - 1 if len(tokens) >= 64 else 0
            if body:
                self.extend_slot(tokens[:body], start, owner, emit_last=False)
            tails.append((tokens[body:], start + body, owner, emit))
        return super().prefill_packed(tails, greedy=greedy)


if __name__ == "__main__":
    from models.qwen3_5_0_8b.generate import main

    main(Model)
