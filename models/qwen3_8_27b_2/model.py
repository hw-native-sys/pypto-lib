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

from models.qwen3_5_0_8b.model import ResidentModel
from models.qwen3_8_27b.config import QWEN3_8_27B as CONFIG
from models.qwen3_8_27b.weights import load_text_weights
from models.qwen3_8_27b_2.forward import (
    INDEPENDENT,
    INTERLEAVED,
    MAX_SEGMENTS,
    MIN_BLOCK,
    PREFILL_WAVE,
    build_forward,
    forward,
    prefill,
)
from models.qwen3_8_27b_2.projection import DECODE_TILE, ROW_TILE


def panel_weight(weight, paired=False):
    """Pack 32-byte K fragments, pairing matching gate/up channels when requested."""
    n, k = weight.shape
    channels = 128 if n % 128 == 0 else 32
    if weight.dtype == torch.int8 and n % 256 == 0:
        channels = 256
        if paired:
            weight = weight.reshape(2, n // 256, 128, k).transpose(0, 1).reshape(n, k)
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
        yield stack(
            layers,
            [n + ".weight" for n in names],
            lambda w: panel_weight(w, paired=names[0] == "mlp.gate_proj"),
        )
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
    capture_prefill_with_decode = True
    # Bound temporary storage for one wave of up to four blocked prompts.
    heap_bytes = 4 * 1024**3
    decode_tile = DECODE_TILE
    packed_prefill_limit = 16
    wide_prefill_kernel = staticmethod(prefill)
    forward_kernel = staticmethod(forward)
    load_weights = staticmethod(load_weights)
    linear_layers, attention_layers = CONFIG.num_linear_layers, CONFIG.num_full_attention_layers
    conv_width, state_width, kv_heads = CONFIG.qkv_width, CONFIG.value_width, CONFIG.num_key_value_heads

    def __init__(self, checkpoint, capacity, device=0, *, ordered_prefill=False, **kwargs):
        # Both paths use the same checkpoint and greedy argmax. Ordered mode
        # preserves the pre-optimization FP32 reduction order for replay.
        self.ordered_prefill = ordered_prefill
        if capacity <= 2048:
            self.packed_prefill_limit = 128
            self.wide_prefill_kernel = build_forward(128, grouped=True, ordered_prefill=ordered_prefill)
        elif ordered_prefill:
            self.wide_prefill_kernel = build_forward(64, ordered_prefill=True)
        super().__init__(checkpoint, capacity, device, **kwargs)
        self._kernels = {ROW_TILE: self.forward_kernel}

    def prepare(self, max_batch_size, max_prefill_tokens):
        """Register reachable decode and prefill kernels before accepting requests."""
        self.execution.prepare(self._kernel(1))
        if max_batch_size > 1:
            self.execution.prepare(self._kernel(8))
        if max_prefill_tokens > 1 or max_batch_size > 8:
            self.execution.prepare(self.forward_kernel)
        if max_batch_size > ROW_TILE:
            self.execution.prepare(self._kernel(DECODE_TILE))
        # The limit is per request. Even page-sized chunks can fill a wider
        # projection when the scheduler admits several prompts together.
        packed_rows = min(max_batch_size, ROW_TILE) * max_prefill_tokens
        if max_prefill_tokens > ROW_TILE or min(packed_rows, self.packed_prefill_limit) > ROW_TILE:
            self.execution.prepare(self.wide_prefill_kernel)
        if max_batch_size > 1 and max_prefill_tokens >= MIN_BLOCK:
            self.execution.prepare(self._kernel(PREFILL_WAVE))

    def _kernel(self, tile):
        if tile not in self._kernels:
            packed = tile == PREFILL_WAVE
            grouped = (packed and self.capacity <= 2048) or tile in (8, DECODE_TILE)
            self._kernels[tile] = build_forward(
                tile, batch_prefill=packed, grouped=grouped, ordered_prefill=self.ordered_prefill,
            )
        return self._kernels[tile]

    def _dispatch(self, tokens, positions, owners, rows, mode, prefill, logits, sampled):
        count = len(tokens)
        unique = len(set(owners.tolist()))
        # Only contiguous sequences need a host-side state slice. Independent
        # and interleaved rows resolve the current owner on the device.
        if unique == count and count <= (ROW_TILE if prefill else DECODE_TILE):
            kernel = self._kernel(next(t for t in (1, 8, ROW_TILE, DECODE_TILE) if count <= t))
            spans = (INDEPENDENT,) + (0,) * (2 * MAX_SEGMENTS - 1)
        elif unique == 1:
            kernel = self.wide_prefill_kernel if count > ROW_TILE else self.forward_kernel
            spans = (1, int(owners[0])) + (0,) * (2 * MAX_SEGMENTS - 2)
        else:
            wide = prefill and ROW_TILE < count <= self.packed_prefill_limit
            kernel = self.wide_prefill_kernel if wide else self.forward_kernel
            spans = (INTERLEAVED,) + (0,) * (2 * MAX_SEGMENTS - 1)
        self._execute(kernel, tokens, positions, owners, rows, mode, prefill, logits, sampled, spans)

    def _prefill_group(self, chunks, greedy):
        if self.failed:
            raise RuntimeError("Cache state is indeterminate after an execution failure")
        if torch.any((self.table < 0) | (self.table >= self.num_pages)):
            raise ValueError("Page table references a row outside the physical pool")
        # Keep each captured prefill within one projection tile. The host graph
        # otherwise grows with both the wave count and the number of segments.
        results = []
        start, occupied = 0, 0
        for i, (tokens, *_) in enumerate(chunks):
            if occupied + len(tokens) > PREFILL_WAVE:
                results.append(self._prefill_wave(chunks[start:i], greedy))
                start, occupied = i, 0
            occupied += len(tokens)
        results.append(self._prefill_wave(chunks[start:], greedy))
        emitted = [result for result in results if result is not None]
        if len(emitted) > 1:
            return torch.cat(emitted)
        return emitted[0] if emitted else None

    def _prefill_wave(self, group, greedy):
        count = sum(len(chunk[0]) for chunk in group)
        ids = torch.empty(count, dtype=torch.int32)
        positions = torch.empty_like(ids)
        owners = torch.empty_like(ids)
        # HBG host orchestration accepts scalars. Supply the segment count,
        # then alternating owners and exclusive ends. The last bound is the
        # input extent, so four sequences require only three interior ends.
        spans = [0] * (2 * MAX_SEGMENTS)
        spans[0] = len(group)
        cursor = 0
        selected = []
        for i, (tokens, start, owner, emit) in enumerate(group):
            end = cursor + len(tokens)
            ids[cursor:end] = torch.as_tensor(tokens, dtype=torch.int32, device="cpu")
            positions[cursor:end] = torch.arange(start, start + len(tokens), dtype=torch.int32)
            owners[cursor:end] = owner
            spans[2 * i + 1] = owner
            if i + 1 < MAX_SEGMENTS:
                spans[2 * i + 2] = end
            if emit:
                selected.append(end - 1)
            cursor = end
        rows = torch.tensor(selected or [0], dtype=torch.int32)
        mode = (2 if greedy else 1) if selected else 0
        logits = torch.empty(len(rows), CONFIG.vocab_size if mode == 1 else 16, dtype=torch.bfloat16)
        sampled = torch.empty(len(rows), 16, dtype=torch.int32)
        try:
            self._execute(
                self._kernel(PREFILL_WAVE), ids, positions, owners, rows, mode, True, logits, sampled, tuple(spans),
            )
        except BaseException:
            self.failed = True
            raise
        if mode and greedy:
            return sampled[:, 0].clone()
        return logits.float() if mode else None

    def prefill_packed(self, chunks, *, greedy=False):
        if len(chunks) <= 1 or all(len(tokens) < MIN_BLOCK for tokens, *_ in chunks):
            return super().prefill_packed(chunks, greedy=greedy)
        if len(chunks) > 16 or len({chunk[2] for chunk in chunks}) != len(chunks):
            raise ValueError("A packed prefill requires at most 16 distinct owners")
        for tokens, start, owner, _ in chunks:
            ids = torch.as_tensor(tokens)
            if (ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64) or len(ids) == 0
                    or not 0 <= start <= self.capacity - len(ids) or not 0 <= owner < self.slots
                    or torch.any((ids < 0) | (ids >= CONFIG.vocab_size))):
                raise ValueError("Invalid packed prefill chunk")
        # Match the independent append boundary. Splitting off the last token would
        # change the FP32 accumulation order for a blocked recurrent prefill.
        span = 128 if self.capacity <= 2048 else 64
        if all(MIN_BLOCK <= len(tokens) <= span for tokens, *_ in chunks):
            return self._prefill_group(chunks, greedy)
        results = {}
        for offset in range(0, max(len(chunk[0]) for chunk in chunks), span):
            wide, short = [], []
            for tokens, start, owner, emit in chunks:
                if offset >= len(tokens):
                    continue
                part = tokens[offset : offset + span]
                publish = emit and offset + len(part) == len(tokens)
                group = wide if len(part) >= MIN_BLOCK else short
                group.append((part, start + offset, owner, publish))
            # Short tails use the chronological recurrence. Pack them without
            # splitting any sequence that uses the blocked FP32 solve.
            for group in (wide, short):
                if not group:
                    continue
                if len(group) == 1 or len(group[0][0]) < MIN_BLOCK:
                    values = super().prefill_packed(group, greedy=greedy)
                else:
                    values = self._prefill_group(group, greedy)
                emitted = [owner for _, _, owner, publish in group if publish]
                for i, owner in enumerate(emitted):
                    results[owner] = values[i : i + 1]
        selected = [results[owner] for _, _, owner, emit in chunks if emit]
        return torch.cat(selected) if selected else None


if __name__ == "__main__":
    from models.qwen3_5_0_8b.generate import main

    main(Model)
